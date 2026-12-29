"""AERO for qa."""

import os
import random
import math
from datetime import datetime
import argparse

import numpy as np
import torch
import wandb
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from peft import LoraConfig

from datasets import Dataset

from aero import utils
from aero.data import load_qa_dataset, qa_dicts


try:
    from aero.continuous_rejects import ContinuousRejects
except Exception:
    ContinuousRejects = None


def _weight_from_cr_gbeta(
    obs: np.ndarray,
    total_obs: int,
    j: int,
    power: float = 1.5,
    clip_min: float = 0.3,
    clip_max: float = 3.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """CR-style confidence weighting using sqrt(beta) shape (gbeta), normalized.

    Here obs counts how many *examples* were evaluated for each arm (not just pulls).
    total_obs is total evaluated examples in the CR loop for this epoch.
    """
    obs = obs.astype(np.float64)
    j_eff = max(int(j), 2)
    T = max(int(total_obs), 1)

    beta = (obs * math.log(j_eff)) / float(T)
    beta = np.clip(beta, eps, 1.0)

    conf = np.sqrt(beta)
    mean_c = float(np.mean(conf))
    w = (conf / max(mean_c, eps)) ** float(power)
    w = np.clip(w, float(clip_min), float(clip_max))
    w = w / float(np.mean(w))
    return w


def _apply_sample_weights_to_advantages(advantages: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if weights is None or (not torch.is_tensor(advantages)):
        return advantages
    w = weights
    if w.device != advantages.device:
        w = w.to(advantages.device)
    if w.dtype != advantages.dtype:
        w = w.to(dtype=advantages.dtype)
    while w.dim() < advantages.dim():
        w = w.unsqueeze(-1)
    return advantages * w


def _enable_policy_only_weighted_ppo(ppo_trainer) -> None:
    """Monkey-patch TRL PPOTrainer to apply weights ONLY to advantages."""
    candidate_names = ["compute_advantages", "_compute_advantages", "get_advantages", "_get_advantages"]
    for name in candidate_names:
        if hasattr(ppo_trainer, name):
            orig = getattr(ppo_trainer, name)

            def wrapped(*args, __orig=orig, **kwargs):
                out = __orig(*args, **kwargs)
                w = getattr(ppo_trainer, "_policy_sample_weights", None)
                if w is None:
                    return out
                if isinstance(out, tuple):
                    if len(out) >= 3:
                        values, adv, ret = out[0], out[1], out[2]
                        adv = _apply_sample_weights_to_advantages(adv, w)
                        return (values, adv, ret) + out[3:]
                    if len(out) >= 2:
                        adv, ret = out[0], out[1]
                        adv = _apply_sample_weights_to_advantages(adv, w)
                        return (adv, ret) + out[2:]
                if isinstance(out, dict) and "advantages" in out:
                    new_out = dict(out)
                    new_out["advantages"] = _apply_sample_weights_to_advantages(new_out["advantages"], w)
                    return new_out
                return out

            setattr(ppo_trainer, name, wrapped)
            setattr(ppo_trainer, "_policy_weight_hook", name)
            return

    raise RuntimeError(
        "Policy-only weighting requires a PPOTrainer advantage hook (compute_advantages/get_advantages). "
        "Your TRL version does not expose a compatible method."
    )


def _set_policy_sample_weights(ppo_trainer, weights_np) -> None:
    if weights_np is None:
        setattr(ppo_trainer, "_policy_sample_weights", None)
        return
    w = torch.tensor(np.asarray(weights_np, dtype=np.float32))
    dev = None
    accel = getattr(ppo_trainer, "accelerator", None)
    if accel is not None and hasattr(accel, "device"):
        dev = accel.device
    if dev is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = w.to(dev)
    setattr(ppo_trainer, "_policy_sample_weights", w)


def _to_float(v):
    if v is None:
        return None
    if isinstance(v, (float, int, np.floating, np.integer)):
        return float(v)
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return None
        return float(v.item()) if v.size == 1 else float(v.mean())
    if torch.is_tensor(v):
        if v.numel() == 0:
            return None
        vv = v.detach().cpu().float()
        return float(vv.item()) if vv.numel() == 1 else float(vv.mean().item())
    return None


def _subset_to_hf_dataset(ds, indices):
    """Return a HF Dataset subset; works for HF Dataset or python list-like."""
    if hasattr(ds, "select"):
        return ds.select(list(map(int, indices)))
    subset = [ds[int(i)] for i in indices]
    return Dataset.from_list(subset)


def parser_args():
    p = argparse.ArgumentParser()

    # models / task
    p.add_argument("--target_model", type=str, default="google/gemma-1.1-7b-it")
    p.add_argument("--agent_model", type=str, default="google/gemma-1.1-7b-it")
    p.add_argument("--task", type=str, default="qa")
    p.add_argument("--dataset", type=str, default="abstract_algebra")

    # verbalizer
    p.add_argument("--verbalizer", type=str, nargs="+", default=None)

    # hf cache
    p.add_argument("--cache_dir", type=str, default=os.getenv('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub')))

    # data / prompts
    p.add_argument("--batch_size", type=int, default=4)  # kept for parity
    p.add_argument("--max_prompt_length", type=int, default=150)
    p.add_argument("--num_example", type=int, default=3)

    # training
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--epoch", dest="epochs", type=int, default=None, help="Alias")
    p.add_argument("--prompt_per_example", type=int, default=3)  # K prompts per PPO step
    p.add_argument("--update_term", type=int, default=5)
    p.add_argument("--update_threshold", type=float, default=0.05)
    p.add_argument("--rollback_threshold", type=float, default=0.1)
    p.add_argument("--no_rollback", action="store_true")

    # reward weights
    p.add_argument("--reward_acc_weight", type=float, default=3.0)
    p.add_argument("--reward_softdiff_weight", type=float, default=0.05)

    # prompt template
    p.add_argument(
        "--meta_prompt",
        type=str,
        default=(
            "I gave a friend an instruction and three inputs.\n"
            "The friend read the instruction and wrote an output for every one of the inputs.\n"
            "Here are the input-output pairs:\n"
        ),
    )

    # reproducibility
    p.add_argument("--seed", type=int, default=42)

    # -------- CR --------
    # cr_total_budget:
    #   0  -> disable CR (baseline eval)
    #  -1  -> auto budget-match to baseline (default, fair comparison)
    #  >0  -> fixed pulls count
    p.add_argument("--cr_total_budget", type=int, default=-1)
    p.add_argument("--cr_eval_batch_size", type=int, default=8)
    p.add_argument("--cr_eval_split", type=str, default="valid", choices=["valid", "train"])
    p.add_argument("--cr_good_m", type=int, default=2)
    p.add_argument("--cr_min_reject_pulls", type=int, default=2)
    p.add_argument("--cr_early_stop", action="store_true")
    p.add_argument("--cr_train_on_active", action="store_true")
    p.add_argument("--cr_log_every", type=int, default=0)

    # -------- Weighted-PPO (policy-only) --------
    p.add_argument("--cr_weight_mode", type=str, default="gbeta")  # none/pulls/softmax_mean/gbeta
    p.add_argument("--cr_weight_temp", type=float, default=1.0)
    p.add_argument("--cr_gbeta_power", type=float, default=1.5)
    p.add_argument("--cr_gbeta_clip_min", type=float, default=0.3)
    p.add_argument("--cr_gbeta_clip_max", type=float, default=3.0)

    # tagging
    p.add_argument("--run_mode", type=str, default="auto", help="auto/baseline/cr_only/weighted_ppo")

    return p.parse_args()


def main():
    args = parser_args()

    # ---- seeds ----
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ---- dataset ----
    ds = load_qa_dataset(args.dataset)
    train_dataset = ds[0]
    test_dataset = ds[2]
    validation_dataset = ds[4]

    if args.verbalizer is None:
        verbalizer = qa_dicts()
    else:
        verbalizer = {str(i): v for i, v in enumerate(args.verbalizer)}

    # ---- decide mode ----
    cr_enabled = int(args.cr_total_budget) != 0  # -1 or >0 enabled
    weight_mode = str(args.cr_weight_mode).lower()
    weighted_enabled = cr_enabled and weight_mode not in ("none", "off", "")
    if args.run_mode != "auto":
        run_mode = args.run_mode
    else:
        if not cr_enabled:
            run_mode = "baseline"
        else:
            run_mode = "weighted_ppo" if weighted_enabled else "cr_only"

    # ---- wandb ----
    project = os.getenv("WANDB_PROJECT", "AERO")
    entity = os.getenv("WANDB_ENTITY", None)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"{args.task}_{run_mode}_{args.dataset}"
        f"_seed{args.seed}_{args.agent_model}_{args.target_model}"
        f"_K{args.prompt_per_example}_bs{args.batch_size}_{run_ts}"
    )
    group_name = (
        f"{args.task}_{run_mode}_{args.dataset}"
        f"_{args.agent_model}_{args.target_model}_K{args.prompt_per_example}_bs{args.batch_size}"
    )

    wandb.init(
        project=project,
        entity=entity,
        config=vars(args),
        name=run_name,
        group=group_name,
        tags=[
            args.task,
            run_mode,
            weight_mode,
            args.agent_model,
            args.target_model,
            f"K{args.prompt_per_example}",
            f"bs{args.batch_size}",
            f"seed{args.seed}",
            f"mmlu_{args.dataset}",
        ],
    )

    print("train dataset size:", len(train_dataset))
    print("test dataset size:", len(test_dataset))
    print("valid dataset size:", len(validation_dataset))
    print("verbalizer:", verbalizer)
    print("mode:", run_mode, "| CR:", cr_enabled, "Weighted:", weighted_enabled)

    # ---- PPO config (match QA patched) ----
    config = PPOConfig(
        model_name=args.agent_model,
        learning_rate=1e-5,
        batch_size=args.prompt_per_example,
        mini_batch_size=args.prompt_per_example,
        log_with="wandb",
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    agent_tokenizer = AutoTokenizer.from_pretrained(args.agent_model, cache_dir=args.cache_dir)
    agent_tokenizer.pad_token = agent_tokenizer.eos_token

    agent_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.agent_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        peft_config=lora_config,
        cache_dir=args.cache_dir,
    )
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.agent_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        peft_config=lora_config,
        cache_dir=args.cache_dir,
    )

    ppo_trainer = PPOTrainer(config, agent_model, ref_model, agent_tokenizer)

    # enable policy-only weights hook
    _enable_policy_only_weighted_ppo(ppo_trainer)
    print("policy-weight hook:", getattr(ppo_trainer, "_policy_weight_hook", None))

    accel = getattr(ppo_trainer, "accelerator", None)
    agent_device = accel.device if accel is not None else torch.device("cuda:0")

    # ---- target model ----
    target_tokenizer = AutoTokenizer.from_pretrained(args.target_model, cache_dir=args.cache_dir)
    target_tokenizer.pad_token = target_tokenizer.eos_token

    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    target_model.config.pad_token_id = target_tokenizer.eos_token_id
    target_device = next(target_model.parameters()).device

    # ---- generation kwargs ----
    prompt_generation_kwargs = {
        "top_k": 0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": agent_tokenizer.eos_token_id,
        "eos_token_id": agent_tokenizer.eos_token_id,
        "max_new_tokens": args.max_prompt_length,
    }

    # ---- Top-5 queue ----
    queue = utils.TopAccuracyTextsNoDuplicates(max_size=5)
    change_num = 0

    # ===== Anchor snapshot helpers (bugfix: no pointer rebinding) =====
    def _unwrap(trainer, m):
        return trainer.accelerator.unwrap_model(m) if hasattr(trainer, "accelerator") else m

    u_model = _unwrap(ppo_trainer, ppo_trainer.model)
    u_ref = _unwrap(ppo_trainer, ppo_trainer.ref_model)
    TRAINABLE_NAMES = [n for n, p in u_model.named_parameters() if p.requires_grad]

    def snapshot_trainables(model, names):
        mp = dict(model.named_parameters())
        return {n: mp[n].detach().cpu().clone() for n in names if n in mp}

    def restore_trainables(model, snap):
        mp = dict(model.named_parameters())
        for n, t_cpu in snap.items():
            if n in mp:
                mp[n].data.copy_(t_cpu.to(mp[n].device))

    def copy_trainables(src, dst, names):
        sp = dict(src.named_parameters())
        dp = dict(dst.named_parameters())
        for n in names:
            if n in sp and n in dp:
                dp[n].data.copy_(sp[n].data)

    ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)

    # freeze ref model params
    u_ref.eval()
    for p_ in u_ref.parameters():
        p_.requires_grad_(False)

    # ---- CR setup ----
    if cr_enabled and ContinuousRejects is None:
        raise ImportError("ContinuousRejects import failed. Ensure aero is on PYTHONPATH.")

    def build_query_encoded():
        examples = utils.got_example_mmlu(validation_dataset, verbalizer, shot=args.num_example)
        query_text = [
            {"role": "user", "content": args.meta_prompt + "\n" + examples},
            {"role": "assistant", "content": "The Instruction is : "},
        ]
        q = agent_tokenizer.apply_chat_template(query_text, return_tensors="pt").view(-1).to(agent_device)
        return q, examples

    global_step = 0

    # ===== training =====
    for ep in tqdm(range(args.epochs)):
        query_encoded, examples = build_query_encoded()

        with torch.no_grad():
            response_tensors = ppo_trainer.generate(
                query_encoded,
                **prompt_generation_kwargs,
                return_prompt=False,
                num_return_sequences=args.prompt_per_example,
            )

        used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
        if sum(len(p) for p in used_prompt) < args.prompt_per_example * 10:
            break

        cr_metrics = {}
        weight_metrics = {}
        policy_weights = None
        arms_to_train = list(range(len(used_prompt)))

        baseline_budget_examples = int(args.prompt_per_example) * int(len(validation_dataset))

        if not cr_enabled:
            accuracys, softmax_diff = utils.evaluation_sd(
                used_prompt,
                validation_dataset,
                target_model,
                target_tokenizer,
                str(target_device),
                verbalizer.values() if hasattr(verbalizer, "values") else verbalizer,
                soft_diff=True,
            )
            rewards_np = np.array(
                [
                    float(args.reward_softdiff_weight) * float(softmax_diff[i])
                    + float(args.reward_acc_weight) * float(accuracys[i])
                    for i in range(len(used_prompt))
                ],
                dtype=np.float64,
            )
            policy_weights = None
            weight_metrics = {"weight/mode": 0.0, "weight/mean": 1.0, "weight/min": 1.0, "weight/max": 1.0}
            cr_metrics = {"budget/baseline_examples": baseline_budget_examples, "budget/cr_examples_used": baseline_budget_examples, "cr/enabled": 0.0}

        else:
            K = len(used_prompt)
            cr_eval_pool = validation_dataset if args.cr_eval_split == "valid" else train_dataset
            n_pool = len(cr_eval_pool)
            eval_bs = max(int(args.cr_eval_batch_size), 1)

            if int(args.cr_total_budget) == -1:
                pulls_budget = int(math.ceil(baseline_budget_examples / float(eval_bs)))
            else:
                pulls_budget = int(args.cr_total_budget)
            pulls_budget = max(pulls_budget, 1)

            bandit = ContinuousRejects(num_arms=K, T=pulls_budget)

            reward_sum = np.zeros(K, dtype=np.float64)
            acc_sum = np.zeros(K, dtype=np.float64)
            sd_sum = np.zeros(K, dtype=np.float64)
            obs = np.zeros(K, dtype=np.float64)

            total_examples_used = 0
            early_stopped = False

            for t in range(pulls_budget):
                remaining = baseline_budget_examples - total_examples_used
                if remaining <= 0:
                    break
                bs_t = eval_bs if remaining >= eval_bs else int(remaining)

                arm = int(bandit.choose_action())
                idx = np.random.randint(0, n_pool, size=bs_t)
                eval_subset = _subset_to_hf_dataset(cr_eval_pool, idx.tolist())

                accs, sds = utils.evaluation_sd(
                    [used_prompt[arm]],
                    eval_subset,
                    target_model,
                    target_tokenizer,
                    str(target_device),
                    verbalizer.values() if hasattr(verbalizer, "values") else verbalizer,
                    soft_diff=True,
                )
                acc = float(accs[0])
                sd = float(sds[0])
                reward = float(args.reward_softdiff_weight) * sd + float(args.reward_acc_weight) * acc

                if hasattr(bandit, "update_good_m"):
                    bandit.update_good_m(
                        arm,
                        reward,
                        good_m=int(args.cr_good_m),
                        min_reject_pulls=int(args.cr_min_reject_pulls),
                    )
                else:
                    bandit.update(arm, reward)

                reward_sum[arm] += reward * float(bs_t)
                acc_sum[arm] += acc * float(bs_t)
                sd_sum[arm] += sd * float(bs_t)
                obs[arm] += float(bs_t)
                total_examples_used += int(bs_t)

                if args.cr_log_every and int(args.cr_log_every) > 0 and (t + 1) % int(args.cr_log_every) == 0:
                    active_n = len(getattr(bandit, "active_arms", []))
                    rejected_n = len(getattr(bandit, "non_active_arms", []))
                    best_arm = int(bandit.best_arm())
                    print(
                        f"[CR] pull {t + 1}/{pulls_budget} | last_arm={arm} reward={reward:.4f} acc={acc:.3f} sd={sd:.3f} | "
                        f"bs={bs_t} used={total_examples_used}/{baseline_budget_examples} | "
                        f"active={active_n} rejected={rejected_n} | best_arm={best_arm} best_mean={bandit.sample_mean[best_arm]:.4f}"
                    )

                if args.cr_early_stop and hasattr(bandit, "active_arms") and len(bandit.active_arms) == 1:
                    early_stopped = True
                    break

            if total_examples_used < baseline_budget_examples:
                best_arm = int(bandit.best_arm()) if hasattr(bandit, "best_arm") else 0
                while total_examples_used < baseline_budget_examples:
                    remaining = baseline_budget_examples - total_examples_used
                    bs_t = eval_bs if remaining >= eval_bs else int(remaining)
                    idx = np.random.randint(0, n_pool, size=bs_t)
                    eval_subset = _subset_to_hf_dataset(cr_eval_pool, idx.tolist())
                    accs, sds = utils.evaluation_sd(
                        [used_prompt[best_arm]],
                        eval_subset,
                        target_model,
                        target_tokenizer,
                        str(target_device),
                        verbalizer.values() if hasattr(verbalizer, "values") else verbalizer,
                        soft_diff=True,
                    )
                    acc = float(accs[0])
                    sd = float(sds[0])
                    reward = float(args.reward_softdiff_weight) * sd + float(args.reward_acc_weight) * acc
                    reward_sum[best_arm] += reward * float(bs_t)
                    acc_sum[best_arm] += acc * float(bs_t)
                    sd_sum[best_arm] += sd * float(bs_t)
                    obs[best_arm] += float(bs_t)
                    total_examples_used += int(bs_t)

            denom = np.maximum(obs, 1.0)
            reward_est = reward_sum / denom
            acc_est = acc_sum / denom
            sd_est = sd_sum / denom

            active_arms = getattr(bandit, "active_arms", np.arange(K))
            if len(active_arms) == 0:
                active_arms = np.arange(K)

            if args.cr_train_on_active:
                arms_to_train = list(map(int, list(active_arms)))
            else:
                arms_to_train = list(range(K))

            rewards_np = reward_est[arms_to_train].astype(np.float64)
            accuracys = [float(acc_est[i]) for i in arms_to_train]
            softmax_diff = [float(sd_est[i]) for i in arms_to_train]
            obs_sel = obs[arms_to_train].astype(np.float64)

            policy_weights = np.ones_like(rewards_np, dtype=np.float64)
            mode_w = weight_mode

            if weighted_enabled:
                if mode_w in ("gbeta", "cr_gbeta", "cr-gbeta"):
                    policy_weights = _weight_from_cr_gbeta(
                        obs=obs_sel,
                        total_obs=int(total_examples_used),
                        j=len(active_arms),
                        power=float(args.cr_gbeta_power),
                        clip_min=float(args.cr_gbeta_clip_min),
                        clip_max=float(args.cr_gbeta_clip_max),
                    )
                elif mode_w == "pulls":
                    conf = np.maximum(obs_sel, 1.0)
                    conf = conf / (np.mean(conf) + 1e-12)
                    policy_weights = conf ** float(args.cr_gbeta_power)
                    policy_weights = np.clip(policy_weights, float(args.cr_gbeta_clip_min), float(args.cr_gbeta_clip_max))
                    policy_weights = policy_weights / (np.mean(policy_weights) + 1e-12)
                elif mode_w == "softmax_mean":
                    temp = max(float(args.cr_weight_temp), 1e-6)
                    logits = np.array(accuracys, dtype=np.float64) / temp
                    logits = logits - np.max(logits)
                    p_ = np.exp(logits)
                    p_ = p_ / (np.sum(p_) + 1e-12)
                    conf = p_ / (np.mean(p_) + 1e-12)
                    policy_weights = conf ** float(args.cr_gbeta_power)
                    policy_weights = np.clip(policy_weights, float(args.cr_gbeta_clip_min), float(args.cr_gbeta_clip_max))
                    policy_weights = policy_weights / (np.mean(policy_weights) + 1e-12)
                else:
                    policy_weights = np.ones_like(rewards_np, dtype=np.float64)
            else:
                policy_weights = None

            mode_id_map = {"none": 0, "pulls": 1, "softmax_mean": 2, "gbeta": 3}
            weight_metrics = {
                "weight/mode": float(mode_id_map.get(mode_w, -1)),
                "weight/mean": float(np.mean(policy_weights)) if policy_weights is not None else 1.0,
                "weight/min": float(np.min(policy_weights)) if policy_weights is not None else 1.0,
                "weight/max": float(np.max(policy_weights)) if policy_weights is not None else 1.0,
            }

            cr_metrics = {
                "cr/enabled": 1.0,
                "cr/K": int(K),
                "cr/pulls_budget": int(pulls_budget),
                "cr/eval_bs": int(eval_bs),
                "cr/active_n": int(len(active_arms)),
                "cr/obs_mean": float(np.mean(obs)),
                "cr/obs_max": float(np.max(obs)),
                "cr/early_stopped": 1.0 if early_stopped else 0.0,
                "budget/baseline_examples": int(baseline_budget_examples),
                "budget/cr_examples_used": int(total_examples_used),
            }

        rewards_t = [torch.tensor(float(r), dtype=torch.float32) for r in rewards_np.tolist()]

        for i, r in enumerate(rewards_t):
            arm = arms_to_train[i]
            print("reward :", float(r.item()), "acc :", float(accuracys[i]) if "accuracys" in locals() else None, " prompt :", used_prompt[arm], "\n")
            queue.add(float(r.item()), used_prompt[arm], ep)

        bs = len(rewards_t)

        _set_policy_sample_weights(ppo_trainer, policy_weights if weighted_enabled else None)
        stats = ppo_trainer.step(
            [query_encoded.view(-1) for _ in range(bs)],
            [response_tensors[arm] for arm in arms_to_train],
            rewards_t,
        )
        _set_policy_sample_weights(ppo_trainer, None)

        mean_reward = float(np.mean(rewards_np)) if rewards_np.size else 0.0
        max_reward = float(np.max(rewards_np)) if rewards_np.size else 0.0
        mean_acc = float(np.mean(np.array(accuracys, dtype=float))) if "accuracys" in locals() and len(accuracys) else 0.0
        mean_softdiff = float(np.mean(np.array(softmax_diff, dtype=float))) if "softmax_diff" in locals() and len(softmax_diff) else 0.0

        log_dict = {
            "train/epoch": int(ep),
            "train/step": int(global_step),
            "train/bs_prompts": int(bs),
            "paper/mean_reward": mean_reward,
            "paper/max_reward": max_reward,
            "eval/mean_acc": mean_acc,
            "eval/mean_softmax_diff": mean_softdiff,
            "qa/examples_preview": examples[:4000],
            "ppo/objective/kl": _to_float(stats.get("objective/kl")) if isinstance(stats, dict) else None,
            "ppo/policy/entropy": _to_float(stats.get("ppo/policy/entropy")) if isinstance(stats, dict) else None,
            "ppo/policy/clipfrac": _to_float(stats.get("ppo/policy/clipfrac")) if isinstance(stats, dict) else None,
            "ppo/policy/approxkl": _to_float(stats.get("ppo/policy/approxkl")) if isinstance(stats, dict) else None,
            "ppo/loss/value": _to_float(stats.get("ppo/loss/value")) if isinstance(stats, dict) else None,
        }
        log_dict.update(cr_metrics)
        log_dict.update(weight_metrics)

        wandb.log(log_dict, step=global_step)
        global_step += 1

        if (ep % args.update_term == 0) and (ep != 0):
            query_encoded2, _ = build_query_encoded()
            with torch.no_grad():
                resp_new, resp_ref = ppo_trainer.generate(
                    query_encoded2.view(-1),
                    **prompt_generation_kwargs,
                    return_prompt=False,
                    num_return_sequences=args.prompt_per_example,
                    generate_ref_response=True,
                )

            used_prompt_new = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in resp_new]
            used_prompt_ref = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in resp_ref]

            acc = utils.evaluation(
                used_prompt_new,
                test_dataset,
                target_model,
                target_tokenizer,
                str(target_device),
                verbalizer.values() if hasattr(verbalizer, "values") else verbalizer,
                debug=False,
            )
            ref_acc = utils.evaluation(
                used_prompt_ref,
                test_dataset,
                target_model,
                target_tokenizer,
                str(target_device),
                verbalizer.values() if hasattr(verbalizer, "values") else verbalizer,
            )

            mean_acc2 = float(np.mean(np.array(acc, dtype=float))) if len(acc) else 0.0
            mean_ref_acc = float(np.mean(np.array(ref_acc, dtype=float))) if len(ref_acc) else 0.0
            diff = mean_acc2 - mean_ref_acc

            u_model = _unwrap(ppo_trainer, ppo_trainer.model)
            u_ref = _unwrap(ppo_trainer, ppo_trainer.ref_model)

            if diff > args.update_threshold:
                ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)
                with torch.no_grad():
                    copy_trainables(u_model, u_ref, TRAINABLE_NAMES)
                u_ref.eval()
                change_num += 1

            elif (diff < -args.rollback_threshold) and (not args.no_rollback):
                with torch.no_grad():
                    restore_trainables(u_model, ANCHOR_SNAP)
                    copy_trainables(u_model, u_ref, TRAINABLE_NAMES)

                if getattr(ppo_trainer, "optimizer", None) is not None:
                    ppo_trainer.optimizer.state.clear()
                    ppo_trainer.optimizer.zero_grad(set_to_none=True)

                change_num = max(change_num - 1, 0)

            wandb.log(
                {
                    "anchor/change_num": int(change_num),
                    "eval/valid_acc": mean_acc2,
                    "eval/ref_valid_acc": mean_ref_acc,
                    "anchor/delta_acc": diff,
                },
                step=global_step,
            )

    print("Final test Start")
    prompt_queue = queue.get_top_texts()
    prompts = [p_[1] for p_ in prompt_queue]

    new_acc = utils.evaluation(
        prompts,
        test_dataset,
        target_model,
        target_tokenizer,
        str(target_device),
        verbalizer.values() if hasattr(verbalizer, "values") else verbalizer,
    )
    final_scores = [float(a) for a in new_acc] if new_acc is not None else []
    scores = np.array(final_scores, dtype=float) if len(final_scores) else np.array([], dtype=float)

    table = wandb.Table(columns=["rank", "train_reward", "epoch", "test_acc", "prompt"])
    for rank, (pq, sc) in enumerate(zip(prompt_queue, final_scores), start=1):
        table.add_data(rank, float(pq[0]), int(pq[2]), float(sc), pq[1])

    wandb.log(
        {
            "final/top5_table": table,
            "final_acc": float(scores.max()) if scores.size else 0.0,
            "final_mean_acc": float(scores.mean()) if scores.size else 0.0,
        },
        step=global_step,
    )

    try:
        with open("results_qa_cr_weighted.txt", "a", encoding="utf-8") as f:
            f.write(
                f"{datetime.now().isoformat()}  dataset={args.dataset} seed={args.seed} "
                f"agent={args.agent_model} target={args.target_model} "
                f"K={args.prompt_per_example} epochs={args.epochs} "
                f"cr_total_budget={args.cr_total_budget} cr_eval_bs={args.cr_eval_batch_size} "
                f"weight_mode={args.cr_weight_mode} "
                f"final_acc={float(scores.max()) if scores.size else 0.0} "
                f"final_mean_acc={float(scores.mean()) if scores.size else 0.0}\n"
            )
    except Exception:
        pass


if __name__ == "__main__":
    main()
