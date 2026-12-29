"""AERO for bigbench generation."""

import os
import random
import math
from datetime import datetime

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
import argparse
import wandb

from aero import utils
from aero.metrics import TASK_TO_METRIC, evaluation_ii_batch
from aero.data import load_bigbench


try:
    from aero.continuous_rejects import ContinuousRejects
except Exception:
    ContinuousRejects = None


def _weight_from_cr_gbeta(
    pulls: np.ndarray,
    total_budget: int,
    j: int,
    power: float = 0.5,
    clip_min: float = 0.5,
    clip_max: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """CR-style confidence weighting using G(beta)=1/sqrt(beta)-1 (engineering mapping).

    We use conf = sqrt(beta), normalize by mean, then raise to `power` and clip.
    """
    pulls = np.asarray(pulls, dtype=np.float64)
    j_eff = max(int(j), 2)
    T = max(int(total_budget), 1)

    beta = (pulls * math.log(j_eff)) / float(T)
    beta = np.clip(beta, eps, 1.0)

    radius = 1.0 / np.sqrt(beta) - 1.0
    conf = 1.0 / (1.0 + radius)  # == sqrt(beta)

    mean_c = float(np.mean(conf))
    w = (conf / max(mean_c, eps)) ** float(power)
    w = np.clip(w, float(clip_min), float(clip_max))
    w = w / float(np.mean(w))
    return w


def _apply_sample_weights_to_advantages(advantages: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if weights is None:
        return advantages
    if not torch.is_tensor(advantages):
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
    candidate_names = [
        "compute_advantages",
        "_compute_advantages",
        "get_advantages",
        "_get_advantages",
    ]

    for name in candidate_names:
        if hasattr(ppo_trainer, name):
            orig = getattr(ppo_trainer, name)

            def wrapped(*args, __orig=orig, **kwargs):
                out = __orig(*args, **kwargs)
                w = getattr(ppo_trainer, "_policy_sample_weights", None)
                if w is None:
                    return out

                # TRL `compute_advantages` usually returns (values, advantages, returns)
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
        "Your installed TRL version does not expose a compatible method name."
    )


def _set_policy_sample_weights(ppo_trainer, weights_np) -> None:
    """Set per-sample weights for the next PPO step (None disables)."""
    if weights_np is None:
        setattr(ppo_trainer, "_policy_sample_weights", None)
        return

    w = torch.tensor(np.asarray(weights_np, dtype=np.float32))
    dev = None
    accel = getattr(ppo_trainer, "accelerator", None)
    if accel is not None and hasattr(accel, "device"):
        dev = accel.device
    if dev is None:
        try:
            dev = next(ppo_trainer.model.parameters()).device
        except Exception:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = w.to(dev)
    setattr(ppo_trainer, "_policy_sample_weights", w)


def parser_args():
    parser = argparse.ArgumentParser()

    # models / task
    parser.add_argument('--target_model', type=str, default='google/gemma-1.1-7b-it')
    parser.add_argument('--agent_model', type=str, default='google/gemma-1.1-7b-it')
    parser.add_argument('--task', type=str, default='bbii_tg')
    parser.add_argument('--dataset', type=str, default='gender_inclusive_sentences_german')

    # hf cache
    parser.add_argument('--cache_dir', type=str, default=os.getenv('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub')))

    # training
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_prompt_length', type=int, default=100)  # align TG runner defaults
    parser.add_argument('--num_example', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=30)

    # generation/evaluation control
    parser.add_argument('--reward_batch_size', type=int, default=8)
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument('--target_max_new_tokens', type=int, default=64)
    parser.add_argument('--target_do_sample', action='store_true')  # default OFF

    # prompt induction template
    parser.add_argument(
        '--meta_prompt',
        type=str,
        default=(
            "I gave a friend an instruction and five inputs.\n"
            "The friend read the instruction and wrote an output for every one of the inputs.\n"
            "Here are the input-output pairs:\n"
        ),
    )

    # PPO
    parser.add_argument('--prompt_per_example', type=int, default=4)

    # anchor / ref update (baseline-aligned)
    parser.add_argument('--update_term', type=int, default=5)
    parser.add_argument('--update_threshold', type=float, default=0.05)
    parser.add_argument('--rollback_threshold', type=float, default=0.1)
    parser.add_argument('--no_rollback', action='store_true')

    # reproducibility
    parser.add_argument('--seed', type=int, default=42)

    # -------- CR (fixed-budget allocation inside each prompt pool; 0 means disabled) --------
    parser.add_argument('--cr_total_budget', type=int, default=0)
    parser.add_argument('--cr_eval_batch_size', type=int, default=8)
    parser.add_argument('--cr_eval_split', type=str, default='train')  # train / validation
    parser.add_argument('--cr_good_m', type=int, default=2)
    parser.add_argument('--cr_min_reject_pulls', type=int, default=2)
    parser.add_argument('--cr_early_stop', action='store_true')
    parser.add_argument('--cr_train_on_active', action='store_true')
    parser.add_argument('--cr_weight_mode', type=str, default='none')  # none / pulls / softmax_mean / gbeta
    parser.add_argument('--cr_weight_temp', type=float, default=1.0)
    parser.add_argument(
        '--cr_strategy',
        type=str,
        default='bandit',
        choices=['bandit', 'uniform'],
        help="bandit=ContinuousRejects; uniform=round-robin (fair fixed-budget baseline w/ same B).",
    )

    # ---- WeightedPPO (confidence) via CR-style G(beta) shape ----
    parser.add_argument('--cr_gbeta_power', type=float, default=0.5)
    parser.add_argument('--cr_gbeta_clip_min', type=float, default=0.5)
    parser.add_argument('--cr_gbeta_clip_max', type=float, default=2.0)

    args = parser.parse_args()
    return args


def main():
    args = parser_args()

    # ---- seed ----
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ---- W&B setup ----
    project = os.getenv("WANDB_PROJECT", "AERO")
    entity = os.getenv("WANDB_ENTITY", None)

    # derive run_mode (for grouping/filter)
    if args.cr_total_budget is None or args.cr_total_budget <= 0:
        run_mode = "baseline"
    else:
        if str(args.cr_strategy).lower() == "uniform":
            run_mode = "baseline_uniform"
        else:
            m = str(args.cr_weight_mode).lower()
            run_mode = "cr_only" if m in ("none", "0", "false") else "weighted_ppo"

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"{args.task}"
        f"_{run_mode}_{args.dataset}"
        f"_seed{args.seed}"
        f"_{args.agent_model}_{args.target_model}"
        f"_K{args.prompt_per_example}_bs{args.batch_size}"
        f"_B{args.cr_total_budget}_w{args.cr_weight_mode}_s{args.cr_strategy}"
        f"_{run_ts}"
    )
    group_name = (
        f"{args.task}"
        f"_{run_mode}_{args.dataset}"
        f"_{args.agent_model}_{args.target_model}"
        f"_K{args.prompt_per_example}_bs{args.batch_size}"
        f"_B{args.cr_total_budget}_w{args.cr_weight_mode}_s{args.cr_strategy}"
    )

    wandb.init(
        project=project,
        entity=entity,
        config=vars(args),
        name=run_name,
        group=group_name,
        tags=[
            args.task,
            "bbii",
            run_mode,
            f"w_{args.cr_weight_mode}",
            f"s_{args.cr_strategy}",
            args.agent_model,
            args.target_model,
            f"K{args.prompt_per_example}",
            f"bs{args.batch_size}",
            f"seed{args.seed}",
            f"bbii_{args.dataset}",
        ],
    )

    # ---- dataset ----
    metrics, train_dataset, test_dataset, verbalizer, task_prefix = load_bigbench(args.dataset)
    validation_dataset = train_dataset  # baseline convention (keep aligned)
    print('task :', args.dataset)
    print('metrics :', metrics)
    print('ii_metric(default) :', TASK_TO_METRIC.get(args.dataset, 'em'))
    print('train_data_size', len(train_dataset))
    print('test_data_size', len(test_dataset))

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # ----- CR eval dataloader (optional) -----
    cr_eval_dataloader = None
    cr_eval_iter = None
    if args.cr_total_budget is not None and args.cr_total_budget > 0:
        if str(args.cr_strategy).lower() == "bandit" and ContinuousRejects is None:
            raise ImportError(
                "ContinuousRejects import failed (aero.continuous_rejects). "
                "Either install/checkout the bandit module or set --cr_strategy uniform."
            )
        cr_eval_dataset = train_dataset if args.cr_eval_split == 'train' else validation_dataset
        cr_eval_dataloader = DataLoader(
            cr_eval_dataset,
            batch_size=args.cr_eval_batch_size,
            shuffle=True,
        )
        cr_eval_iter = iter(cr_eval_dataloader)

    # ---- agent model ----
    config = PPOConfig(
        model_name=args.agent_model,
        learning_rate=1e-5,
        batch_size=args.prompt_per_example,
        mini_batch_size=args.prompt_per_example,
        log_with='wandb',
        vf_coef=0.1,
        gamma=1.0,
        lam=0.95,
        cliprange=0.2,
        cliprange_value=0.2,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    agent_tokenizer = AutoTokenizer.from_pretrained(args.agent_model, cache_dir=args.cache_dir)
    agent_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.agent_model,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        peft_config=lora_config,
        cache_dir=args.cache_dir,
    )
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.agent_model,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        peft_config=lora_config,
        cache_dir=args.cache_dir,
    )
    agent_tokenizer.pad_token = agent_tokenizer.eos_token

    ppo_trainer = PPOTrainer(config, agent_model, ref_model, agent_tokenizer)
    _enable_policy_only_weighted_ppo(ppo_trainer)
    print("policy-weight hook:", getattr(ppo_trainer, "_policy_weight_hook", None))

    # Prefer accelerator device if available (safer than hard-coding cuda:0)
    device = getattr(ppo_trainer, "accelerator", None)
    device = device.device if device is not None else torch.device("cuda:0")

    # ---- target model ----
    target_tokenizer = AutoTokenizer.from_pretrained(args.target_model, cache_dir=args.cache_dir)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16,
        device_map='auto',
    )
    target_model.config.pad_token_id = target_tokenizer.eos_token_id
    target_tokenizer.pad_token = target_tokenizer.eos_token

    # ---- generation kwargs ----
    # (A) Agent prompt generation: sampling ON for exploration
    prompt_generation_kwargs = {
        "top_k": 0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": agent_tokenizer.eos_token_id,
        "eos_token_id": agent_tokenizer.eos_token_id,
        "max_new_tokens": args.max_prompt_length,
    }

    # (B) Target answer generation during reward/eval: deterministic by default
    target_generation_kwargs = {
        "do_sample": bool(args.target_do_sample),
        "pad_token_id": target_tokenizer.eos_token_id,
        "eos_token_id": target_tokenizer.eos_token_id,
        "max_new_tokens": args.target_max_new_tokens,
    }
    if target_generation_kwargs["do_sample"]:
        target_generation_kwargs.update({"top_k": 0, "top_p": 1.0, "temperature": 1.0})

    # ---- Top-5 queue ----
    queue = utils.TopAccuracyTextsNoDuplicates(max_size=5)
    change_num = 0

    # ===== Anchor snapshot helpers (fix ref update / rollback bug) =====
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
        missing = []
        for n, t_cpu in snap.items():
            if n not in mp:
                missing.append(n)
                continue
            mp[n].data.copy_(t_cpu.to(mp[n].device))
        return missing

    def copy_trainables(src, dst, names):
        sp = dict(src.named_parameters())
        dp = dict(dst.named_parameters())
        missing = []
        for n in names:
            if n not in sp or n not in dp:
                missing.append(n)
                continue
            dp[n].data.copy_(sp[n].data)
        return missing

    ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)

    # freeze ref
    u_ref.eval()
    for p in u_ref.parameters():
        p.requires_grad_(False)

    # ---- helpers for logging ----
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

    # ---- query builder ----
    def build_query_encoded():
        examples = utils.got_example_bbh(validation_dataset, verbalizer, shot=args.num_example, metrics=metrics)
        query_text = [
            {"role": "user", "content": args.meta_prompt + "\n" + examples},
            {"role": "assistant", "content": "The instruction was : "}
        ]
        q = agent_tokenizer.apply_chat_template(query_text, return_tensors='pt').view(-1).to(device)
        return q, examples

    # ---- training ----
    global_step = 0
    for ep in tqdm(range(args.epochs)):
        for batch in train_dataloader:
            inputs = batch['text']
            labels = batch['label']

            # Build a fresh query (examples can change with shuffle)
            query_encoded, examples = build_query_encoded()

            with torch.no_grad():
                response_tensors = ppo_trainer.generate(
                    query_encoded,
                    **prompt_generation_kwargs,
                    return_prompt=False,
                    num_return_sequences=args.prompt_per_example
                )
                used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]

            # Stop if prompts are too short (baseline behavior)
            if sum([len(p) for p in used_prompt]) < args.prompt_per_example * 10:
                break

            # ===== Rewards & CR-weighted PPO =====
            weight_metrics = {}
            cr_metrics = {}
            budget_metrics = {}

            if args.cr_total_budget is None or args.cr_total_budget <= 0:
                # ----- Patched baseline: evaluate each prompt once on current train mini-batch -----
                new_ds = Dataset.from_dict({'text': inputs, 'label': labels})

                base_rewards = []
                with torch.no_grad():
                    for prompt in used_prompt:
                        r = evaluation_ii_batch(
                            prompt,
                            new_ds,
                            target_model,
                            target_tokenizer,
                            device,
                            prompt,
                            target_generation_kwargs,
                            args.dataset,
                            batch_size=args.reward_batch_size,
                        )
                        base_rewards.append(float(r))

                policy_weights = np.ones(len(base_rewards), dtype=np.float64)
                arms_to_train = list(range(len(base_rewards)))

                weight_metrics = {
                    'weight/mode': 0.0,
                    'weight/mean': 1.0,
                    'weight/min': 1.0,
                    'weight/max': 1.0,
                    'reward/base_mean': float(np.mean(base_rewards)),
                    'reward/base_min': float(np.min(base_rewards)),
                    'reward/base_max': float(np.max(base_rewards)),
                }

                rewards_t = [torch.tensor(float(r)) for r in base_rewards]
                for i, r in enumerate(rewards_t):
                    queue.add(r.item(), used_prompt[i], ep)

                bs = len(rewards_t)
                _set_policy_sample_weights(ppo_trainer, None)
                stats = ppo_trainer.step(
                    [query_encoded.view(-1) for _ in range(bs)],
                    [resp for resp in response_tensors],
                    rewards_t
                )

                # rough target call estimate
                batch_n = len(inputs) if hasattr(inputs, "__len__") else args.batch_size
                budget_metrics = {
                    "budget/step_mode": 0.0,  # baseline
                    "budget/target_pulls_used": float(args.prompt_per_example),
                    "budget/target_examples_per_pull": float(batch_n),
                    "budget/target_calls_est": float(args.prompt_per_example) * float(batch_n),
                }

            else:
                # ----- CR: fixed-budget allocation over the K prompts -----
                K = len(used_prompt)
                B = int(args.cr_total_budget)

                strategy = str(args.cr_strategy).lower()
                if strategy == "bandit":
                    bandit = ContinuousRejects(num_arms=K, T=B)
                else:
                    # uniform round-robin baseline (same fixed budget B, no bandit advantage)
                    bandit = None
                    rr_t = 0
                    pulls = np.zeros(K, dtype=np.float64)
                    sums = np.zeros(K, dtype=np.float64)

                pulls_used = 0

                for t in range(B):
                    if strategy == "bandit":
                        arm = int(bandit.choose_action())
                    else:
                        arm = int(rr_t % K)
                        rr_t += 1

                    try:
                        eval_batch = next(cr_eval_iter)
                    except StopIteration:
                        cr_eval_iter = iter(cr_eval_dataloader)
                        eval_batch = next(cr_eval_iter)

                    eval_inputs = eval_batch['text']
                    eval_labels = eval_batch['label']
                    if hasattr(eval_inputs, 'tolist'):
                        eval_inputs = eval_inputs.tolist()
                    if hasattr(eval_labels, 'tolist'):
                        eval_labels = eval_labels.tolist()

                    eval_ds = Dataset.from_dict({'text': eval_inputs, 'label': eval_labels})

                    with torch.no_grad():
                        r = evaluation_ii_batch(
                            used_prompt[arm],
                            eval_ds,
                            target_model,
                            target_tokenizer,
                            device,
                            used_prompt[arm],
                            target_generation_kwargs,
                            args.dataset,
                            batch_size=args.cr_eval_batch_size,
                        )
                    reward = float(r)
                    pulls_used += 1

                    if strategy == "bandit":
                        if hasattr(bandit, "update_good_m"):
                            bandit.update_good_m(
                                arm,
                                reward,
                                good_m=args.cr_good_m,
                                min_reject_pulls=args.cr_min_reject_pulls,
                            )
                        else:
                            bandit.update(arm, reward)

                        if args.cr_early_stop and hasattr(bandit, 'active_arms') and len(bandit.active_arms) == 1:
                            break
                    else:
                        pulls[arm] += 1.0
                        sums[arm] += float(reward)

                if strategy == "bandit":
                    mean_rewards = np.asarray(bandit.sample_mean, dtype=np.float64)
                    num_pulls = np.asarray(bandit.num_pulls, dtype=np.float64)
                    active_arms = getattr(bandit, 'active_arms', np.arange(K))
                    if len(active_arms) == 0:
                        active_arms = np.arange(K)
                else:
                    num_pulls = pulls
                    mean_rewards = np.zeros(K, dtype=np.float64)
                    nz = num_pulls > 0
                    mean_rewards[nz] = sums[nz] / np.maximum(num_pulls[nz], 1.0)
                    active_arms = np.arange(K)

                if args.cr_train_on_active and len(active_arms) > 0:
                    arms_to_train = list(map(int, active_arms))
                else:
                    arms_to_train = list(range(K))

                num_pulls_sel = num_pulls[arms_to_train]
                base_rewards = mean_rewards[arms_to_train]

                mode = str(args.cr_weight_mode).lower()
                policy_weights = np.ones_like(base_rewards, dtype=np.float64)

                if mode in ("gbeta", "cr_gbeta", "cr-gbeta"):
                    policy_weights = _weight_from_cr_gbeta(
                        pulls=num_pulls_sel,
                        total_budget=B,
                        j=len(active_arms),
                        power=args.cr_gbeta_power,
                        clip_min=args.cr_gbeta_clip_min,
                        clip_max=args.cr_gbeta_clip_max,
                    )
                elif mode == "pulls":
                    conf = np.maximum(num_pulls_sel.astype(np.float64), 1.0)
                    conf = conf / (np.mean(conf) + 1e-12)
                    policy_weights = conf ** float(args.cr_gbeta_power)
                    policy_weights = np.clip(policy_weights, float(args.cr_gbeta_clip_min), float(args.cr_gbeta_clip_max))
                    policy_weights = policy_weights / (np.mean(policy_weights) + 1e-12)
                elif mode == "softmax_mean":
                    temp = max(float(args.cr_weight_temp), 1e-6)
                    logits = base_rewards.astype(np.float64) / temp
                    logits = logits - np.max(logits)
                    p = np.exp(logits)
                    p = p / (np.sum(p) + 1e-12)
                    conf = p / (np.mean(p) + 1e-12)
                    policy_weights = conf ** float(args.cr_gbeta_power)
                    policy_weights = np.clip(policy_weights, float(args.cr_gbeta_clip_min), float(args.cr_gbeta_clip_max))
                    policy_weights = policy_weights / (np.mean(policy_weights) + 1e-12)
                # else: mode==none -> ones

                mode_id_map = {'none': 0, 'pulls': 1, 'softmax_mean': 2, 'gbeta': 3}
                weight_metrics = {
                    'weight/mode': float(mode_id_map.get(mode, -1)),
                    'weight/mean': float(np.mean(policy_weights)),
                    'weight/min': float(np.min(policy_weights)),
                    'weight/max': float(np.max(policy_weights)),
                    'reward/base_mean': float(np.mean(base_rewards)) if len(base_rewards) else 0.0,
                    'reward/base_min': float(np.min(base_rewards)) if len(base_rewards) else 0.0,
                    'reward/base_max': float(np.max(base_rewards)) if len(base_rewards) else 0.0,
                }

                rewards_t = [torch.tensor(float(r)) for r in base_rewards]
                for j, arm in enumerate(arms_to_train):
                    queue.add(rewards_t[j].item(), used_prompt[int(arm)], ep)

                bs = len(rewards_t)
                _set_policy_sample_weights(ppo_trainer, None if mode in ("none", "0", "false") else policy_weights)
                stats = ppo_trainer.step(
                    [query_encoded.view(-1) for _ in range(bs)],
                    [response_tensors[int(arm)] for arm in arms_to_train],
                    rewards_t
                )
                _set_policy_sample_weights(ppo_trainer, None)

                cr_metrics = {
                    'cr/K': int(K),
                    'cr/B': int(B),
                    'cr/pulls_used': int(pulls_used),
                    'cr/active_n': int(len(active_arms)) if active_arms is not None else int(K),
                    'cr/num_pulls_mean': float(np.mean(num_pulls)) if len(num_pulls) else 0.0,
                    'cr/num_pulls_max': float(np.max(num_pulls)) if len(num_pulls) else 0.0,
                    'cr/mean_reward_pool_mean': float(np.mean(mean_rewards)) if len(mean_rewards) else 0.0,
                    'cr/mean_reward_pool_max': float(np.max(mean_rewards)) if len(mean_rewards) else 0.0,
                }

                budget_metrics = {
                    "budget/step_mode": 1.0 if strategy == "bandit" else 2.0,  # 1=bandit,2=uniform
                    "budget/target_pulls_used": float(pulls_used),
                    "budget/target_examples_per_pull": float(args.cr_eval_batch_size),
                    "budget/target_calls_est": float(pulls_used) * float(args.cr_eval_batch_size),
                }

            # ----- logging -----
            r_stack = torch.stack(rewards_t).detach().float().cpu() if len(rewards_t) else torch.tensor([0.0])
            mean_reward = float(r_stack.mean().item())
            max_reward = float(r_stack.max().item())

            log_dict = {
                "train/epoch": int(ep),
                "train/step_in_epoch": int(global_step),
                "train/bs_prompts": int(len(rewards_t)),

                "paper/mean_reward": mean_reward,
                "paper/max_reward": max_reward,

                "paper/value_loss": _to_float(stats.get("ppo/loss/value")),

                "ppo/objective/kl": _to_float(stats.get("objective/kl")),
                "ppo/policy/entropy": _to_float(stats.get("ppo/policy/entropy")) or _to_float(stats.get("objective/entropy")),
                "ppo/policy/clipfrac": _to_float(stats.get("ppo/policy/clipfrac")),
                "ppo/policy/approxkl": _to_float(stats.get("ppo/policy/approxkl")),
                "ppo/loss/value": _to_float(stats.get("ppo/loss/value")),
                "ppo/loss/policy": _to_float(stats.get("ppo/loss/policy")),

                "bbii/metrics": metrics,
                "bbii/metric_default": TASK_TO_METRIC.get(args.dataset, 'em'),
            }
            log_dict.update(cr_metrics)
            log_dict.update(weight_metrics)
            log_dict.update(budget_metrics)

            wandb.log(log_dict, step=global_step)
            global_step += 1

        # ---- ref/anchor update ----
        if ep % args.update_term == 0 and ep != 0:
            query_encoded, _ = build_query_encoded()
            with torch.no_grad():
                response_tensors, ref_response_tensors = ppo_trainer.generate(
                    query_encoded.view(-1),
                    **prompt_generation_kwargs,
                    return_prompt=False,
                    num_return_sequences=args.prompt_per_example,
                    generate_ref_response=True
                )

            used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
            ref_used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in ref_response_tensors]

            # Use validation_dataset for a more stable ref decision
            eval_ds = validation_dataset

            acc = []
            ref_acc = []
            with torch.no_grad():
                for prompt in used_prompt:
                    ac = evaluation_ii_batch(
                        prompt, eval_ds, target_model, target_tokenizer, device,
                        prompt, target_generation_kwargs, args.dataset,
                        batch_size=args.eval_batch_size
                    )
                    acc.append(float(ac))
                for prompt in ref_used_prompt:
                    ac = evaluation_ii_batch(
                        prompt, eval_ds, target_model, target_tokenizer, device,
                        prompt, target_generation_kwargs, args.dataset,
                        batch_size=args.eval_batch_size
                    )
                    ref_acc.append(float(ac))

            mean_acc = float(np.mean(np.array(acc))) if len(acc) else 0.0
            mean_ref_acc = float(np.mean(np.array(ref_acc))) if len(ref_acc) else 0.0
            diff = mean_acc - mean_ref_acc

            u_model = _unwrap(ppo_trainer, ppo_trainer.model)
            u_ref = _unwrap(ppo_trainer, ppo_trainer.ref_model)

            if diff > args.update_threshold:
                ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)
                with torch.no_grad():
                    copy_trainables(u_model, u_ref, TRAINABLE_NAMES)
                u_ref.eval()
                change_num += 1

            elif diff < -args.rollback_threshold and not args.no_rollback:
                with torch.no_grad():
                    restore_trainables(u_model, ANCHOR_SNAP)
                    copy_trainables(u_model, u_ref, TRAINABLE_NAMES)

                # Clear optimizer state after hard rollback
                ppo_trainer.optimizer.state.clear()
                ppo_trainer.optimizer.zero_grad(set_to_none=True)

                change_num -= 1

            if change_num < 0:
                change_num = 0

            # estimate extra target calls for this ref-eval (2 * K * |eval_ds|)
            try:
                ref_eval_n = len(eval_ds)
            except Exception:
                ref_eval_n = 0
            wandb.log(
                {
                    "anchor/change_num": int(change_num),
                    "eval/valid_acc": mean_acc,
                    "eval/ref_valid_acc": mean_ref_acc,
                    "anchor/delta_acc": diff,
                    "budget/ref_eval_calls_est": float(2 * args.prompt_per_example * ref_eval_n) if ref_eval_n else 0.0,
                },
                step=global_step
            )

    # ---- final test ----
    print('Final test Start')
    prompt_queue = queue.get_top_texts()
    prompts = [p[1] for p in prompt_queue]

    final_scores = []
    with torch.no_grad():
        for prompt in prompts:
            s = evaluation_ii_batch(
                prompt,
                test_dataset,
                target_model,
                target_tokenizer,
                device,
                prompt,
                target_generation_kwargs,
                args.dataset,
                batch_size=args.eval_batch_size,
            )
            final_scores.append(float(s))

    scores = np.array(final_scores, dtype=float)
    best_idx = int(scores.argmax()) if len(scores) else -1

    table = wandb.Table(columns=["rank", "train_reward", "epoch", "test_score", "prompt"])
    for rank, (p, sc) in enumerate(zip(prompt_queue, final_scores), start=1):
        table.add_data(rank, float(p[0]), int(p[2]), float(sc), p[1])

    wandb.log({
        "final/top5_table": table,
        "final_acc": float(scores.max()) if len(scores) else None,
        "final_mean_acc": float(scores.mean()) if len(scores) else None,
        "final/best_prompt": prompt_queue[best_idx][1] if best_idx >= 0 else None,
        "final/best_epoch": int(prompt_queue[best_idx][2]) if best_idx >= 0 else None,
        "final/best_reward": float(prompt_queue[best_idx][0]) if best_idx >= 0 else None,
        "final/best_score": float(scores[best_idx]) if best_idx >= 0 else None,
    })


if __name__ == '__main__':
    main()
