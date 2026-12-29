"""AERO for induction."""

import os
import random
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
import math

from aero import utils
from aero.metrics import load_ii_data, got_example_ii, TASK_TO_METRIC, evaluation_ii_batch, ii_collate_fn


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
    """CR-style confidence weighting using G(beta)=1/sqrt(beta)-1.

    See classification.py for the same engineering mapping.
    """
    pulls = pulls.astype(np.float64)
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
    """Multiply per-sample weights into advantages (policy-gradient signal) only."""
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
    parser.add_argument('--task', type=str, default='generation')
    parser.add_argument('--dataset', type=str, default='active_to_passive')

    # hf cache
    parser.add_argument('--cache_dir', type=str, default=os.getenv('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub')))

    # training
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_prompt_length', type=int, default=150)
    parser.add_argument('--num_example', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--prompt_per_example', type=int, default=4)

    # generation/evaluation control
    parser.add_argument('--reward_batch_size', type=int, default=8)
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument('--target_max_new_tokens', type=int, default=64)
    parser.add_argument('--target_do_sample', action='store_true')

    parser.add_argument(
        '--meta_prompt',
        type=str,
        default=(
            "I gave a friend an instruction and five inputs.\n"
            "The friend read the instruction and wrote an output for every one of the inputs.\n"
            "Here are the input-output pairs:\n"
        )
    )

    # anchor / ref update (align with tc)
    parser.add_argument('--update_term', type=int, default=5)
    parser.add_argument('--update_threshold', type=float, default=0.05)
    parser.add_argument('--rollback_threshold', type=float, default=0.1)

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

    device = 'cuda:0'

    # ---- W&B setup ----
    project = os.getenv("WANDB_PROJECT", "AERO")
    entity = os.getenv("WANDB_ENTITY", None)

    # derive run_mode (for grouping/filter) from CR switches
    if args.cr_total_budget is None or args.cr_total_budget <= 0:
        run_mode = "baseline"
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
        f"_B{args.cr_total_budget}_w{args.cr_weight_mode}"
        f"_{run_ts}"
    )
    group_name = (
        f"{args.task}"
        f"_{run_mode}_{args.dataset}"
        f"_{args.agent_model}_{args.target_model}"
        f"_K{args.prompt_per_example}_bs{args.batch_size}"
        f"_B{args.cr_total_budget}_w{args.cr_weight_mode}"
    )

    wandb.init(
        project=project,
        entity=entity,
        config=vars(args),
        name=run_name,
        group=group_name,
        tags=[
            args.task,
            "ii",
            run_mode,
            f"w_{args.cr_weight_mode}",
            args.agent_model,
            args.target_model,
            f"K{args.prompt_per_example}",
            f"bs{args.batch_size}",
            f"seed{args.seed}",
            f"ii_{args.dataset}",
        ],
    )

    # ---- dataset ----
    train_dataset, test_dataset, validation_dataset = load_ii_data(args.dataset)
    print('task :', args.dataset)
    print('metric :', TASK_TO_METRIC.get(args.dataset, 'em'))
    print('train_data_size', len(train_dataset))
    print('test_data_size', len(test_dataset))

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=ii_collate_fn)

    # ----- CR eval dataloader (optional) -----
    cr_eval_dataloader = None
    cr_eval_iter = None
    if args.cr_total_budget is not None and args.cr_total_budget > 0:
        if ContinuousRejects is None:
            raise ImportError(
                "ContinuousRejects import failed (aero.continuous_rejects). "
                "Either install/checkout the bandit module or set --cr_total_budget 0."
            )
        cr_eval_dataset = train_dataset if args.cr_eval_split == 'train' else validation_dataset
        cr_eval_dataloader = DataLoader(
            cr_eval_dataset,
            batch_size=args.cr_eval_batch_size,
            shuffle=True,
            collate_fn=ii_collate_fn,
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

    # (A) Prompt generation for the AGENT (sampling ON for exploration)
    prompt_generation_kwargs = {
        "top_k": 0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": agent_tokenizer.eos_token_id,
        "eos_token_id": agent_tokenizer.eos_token_id,
        "max_new_tokens": args.max_prompt_length,
    }

    # (B) Answer generation for the TARGET during evaluation (sampling OFF by default)
    generation_kwargs = {
        "do_sample": bool(args.target_do_sample),
        "pad_token_id": target_tokenizer.eos_token_id,
        "eos_token_id": target_tokenizer.eos_token_id,
        "max_new_tokens": args.target_max_new_tokens,
    }
    if generation_kwargs["do_sample"]:
        generation_kwargs.update({"top_k": 0, "top_p": 1.0, "temperature": 1.0})

    # ---- Top-5 queue ----
    queue = utils.TopAccuracyTextsNoDuplicates(max_size=5)
    change_num = 0

    # ===== Bugfix: anchor snapshot rollback (align with tc) =====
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
            return float(v.detach().cpu().item()) if v.numel() == 1 else float(v.detach().cpu().float().mean().item())
        return None

    # ---- training ----
    global_step = 0
    for ep in tqdm(range(args.epochs)):
        for batch in train_dataloader:
            inputs = batch['text']
            labels = batch['label']

            examples = got_example_ii(validation_dataset, shot=args.num_example)

            with torch.no_grad():
                query_text = [
                    {"role": "user", "content": args.meta_prompt + '\n' + examples},
                    {"role": "assistant", "content": "The instruction was : "},
                ]
                # print("\n===== Meta_PROMPT =====")
                # print(f"\n{query_text}\n")

                query_encoded = agent_tokenizer.apply_chat_template(query_text, return_tensors='pt').view(-1).to(device)

                response_tensors = ppo_trainer.generate(
                    query_encoded,
                    **prompt_generation_kwargs,
                    return_prompt=False,
                    num_return_sequences=args.prompt_per_example,
                )

                used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
                # print("\n===== USED_PROMPT =====")
                # for i, p in enumerate(used_prompt):
                #     print(f"\n----- [{i}] -----\n{p}\n")

            if sum([len(p) for p in used_prompt]) < args.prompt_per_example * 10:
                break

            # ===== Rewards & CR-weighted PPO =====
            weight_metrics = {}
            cr_metrics = {}

            if args.cr_total_budget is None or args.cr_total_budget <= 0:
                # ----- baseline: reward on full 32-example induce-train split -----
                reward_ds = train_dataset
                base_rewards = []
                with torch.no_grad():
                    for prompt in used_prompt:
                        r = evaluation_ii_batch(
                            prompt,
                            reward_ds,
                            target_model,
                            target_tokenizer,
                            device,
                            prompt,
                            generation_kwargs,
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
                    # print('reward :', r.item(), ' prompt :', used_prompt[i], '\n')
                    queue.add(r.item(), used_prompt[i], ep)

                bs = len(rewards_t)
                _set_policy_sample_weights(ppo_trainer, None)
                stats = ppo_trainer.step(
                    [query_encoded.view(-1) for _ in range(bs)],
                    [response for response in response_tensors],
                    rewards_t,
                )

            else:
                # ----- CR: fixed-budget ContinuousRejects over the K prompts -----
                K = len(used_prompt)
                bandit = ContinuousRejects(num_arms=K, T=args.cr_total_budget)

                for t in range(args.cr_total_budget):
                    arm = bandit.choose_action()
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
                            generation_kwargs,
                            args.dataset,
                            batch_size=args.cr_eval_batch_size,
                        )
                    reward = float(r)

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

                mean_rewards = bandit.sample_mean.astype(np.float64)
                num_pulls = bandit.num_pulls.astype(np.float64)

                active_arms = getattr(bandit, 'active_arms', np.arange(K))
                if len(active_arms) == 0:
                    active_arms = np.arange(K)

                if args.cr_train_on_active:
                    arms_to_train = list(active_arms)
                else:
                    arms_to_train = list(range(K))

                num_pulls_sel = num_pulls[arms_to_train]
                base_rewards = mean_rewards[arms_to_train]

                mode = str(args.cr_weight_mode).lower()
                policy_weights = np.ones_like(base_rewards, dtype=np.float64)

                if mode in ("gbeta", "cr_gbeta", "cr-gbeta"):
                    policy_weights = _weight_from_cr_gbeta(
                        pulls=num_pulls_sel,
                        total_budget=args.cr_total_budget,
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

                mode_id_map = {'none': 0, 'pulls': 1, 'softmax_mean': 2, 'gbeta': 3}
                weight_metrics = {
                    'weight/mode': float(mode_id_map.get(mode, -1)),
                    'weight/mean': float(np.mean(policy_weights)),
                    'weight/min': float(np.min(policy_weights)),
                    'weight/max': float(np.max(policy_weights)),
                    'reward/base_mean': float(np.mean(base_rewards)),
                    'reward/base_min': float(np.min(base_rewards)),
                    'reward/base_max': float(np.max(base_rewards)),
                }

                rewards_t = [torch.tensor(float(r)) for r in base_rewards]
                for j, arm in enumerate(arms_to_train):
                    # print('reward :', rewards_t[j].item(), ' prompt :', used_prompt[arm], '\n')
                    queue.add(rewards_t[j].item(), used_prompt[arm], ep)

                bs = len(rewards_t)
                _set_policy_sample_weights(ppo_trainer, policy_weights)
                stats = ppo_trainer.step(
                    [query_encoded.view(-1) for _ in range(bs)],
                    [response_tensors[arm] for arm in arms_to_train],
                    rewards_t,
                )
                _set_policy_sample_weights(ppo_trainer, None)

                cr_metrics = {
                    'cr/K': int(K),
                    'cr/B': int(args.cr_total_budget),
                    'cr/active_n': int(len(active_arms)),
                    'cr/num_pulls_mean': float(np.mean(num_pulls)),
                    'cr/num_pulls_max': float(np.max(num_pulls)),
                    'cr/mean_reward_pool_mean': float(np.mean(mean_rewards)),
                    'cr/mean_reward_pool_max': float(np.max(mean_rewards)),
                }

            # ----- logging -----
            r_stack = torch.stack(rewards_t).detach().float().cpu()
            mean_reward = float(r_stack.mean().item())
            value_loss = _to_float(stats.get("ppo/loss/value"))
            kl = _to_float(stats.get("objective/kl"))
            entropy = _to_float(stats.get("ppo/policy/entropy")) or _to_float(stats.get("objective/entropy"))
            clipfrac = _to_float(stats.get("ppo/policy/clipfrac"))
            approxkl = _to_float(stats.get("ppo/policy/approxkl"))

            log_dict = {
                "train/epoch": int(ep),
                "train/bs_prompts": int(len(rewards_t)),
                "paper/mean_reward": mean_reward,
                "paper/value_loss": value_loss,
                "ppo/objective/kl": kl,
                "ppo/policy/entropy": entropy,
                "ppo/policy/clipfrac": clipfrac,
                "ppo/policy/approxkl": approxkl,
                "ii/metric": TASK_TO_METRIC.get(args.dataset, 'em'),
            }
            log_dict.update(cr_metrics)
            log_dict.update(weight_metrics)
            wandb.log(log_dict, step=global_step)
            global_step += 1

        # ----- ref/anchor update -----
        if ep % args.update_term == 0 and ep != 0:
            response_tensors, ref_response_tensors = ppo_trainer.generate(
                query_encoded.view(-1),
                **prompt_generation_kwargs,
                return_prompt=False,
                num_return_sequences=args.prompt_per_example,
                generate_ref_response=True,
            )
            used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
            ref_used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in ref_response_tensors]

            eval_ds = validation_dataset
            acc = []
            for prompt in used_prompt:
                ac = evaluation_ii_batch(
                    prompt,
                    eval_ds,
                    target_model,
                    target_tokenizer,
                    device,
                    prompt,
                    generation_kwargs,
                    args.dataset,
                    batch_size=args.eval_batch_size,
                )
                acc.append(float(ac))

            ref_acc = []
            for prompt in ref_used_prompt:
                ac = evaluation_ii_batch(
                    prompt,
                    eval_ds,
                    target_model,
                    target_tokenizer,
                    device,
                    prompt,
                    generation_kwargs,
                    args.dataset,
                    batch_size=args.eval_batch_size,
                )
                ref_acc.append(float(ac))

            mean_acc = float(np.mean(np.array(acc)))
            mean_ref_acc = float(np.mean(np.array(ref_acc)))
            diff = mean_acc - mean_ref_acc

            u_model = _unwrap(ppo_trainer, ppo_trainer.model)
            u_ref = _unwrap(ppo_trainer, ppo_trainer.ref_model)

            if diff > args.update_threshold:
                ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)
                with torch.no_grad():
                    miss_ref = copy_trainables(u_model, u_ref, TRAINABLE_NAMES)
                u_ref.eval()
                # print("update ref/anchor | missing_to_ref:", len(miss_ref))
                change_num += 1

            elif diff < -args.rollback_threshold:
                with torch.no_grad():
                    miss_rb = restore_trainables(u_model, ANCHOR_SNAP)
                    miss_ref = copy_trainables(u_model, u_ref, TRAINABLE_NAMES)
                u_model.train()
                ppo_trainer.optimizer.state.clear()
                ppo_trainer.optimizer.zero_grad(set_to_none=True)
                # print("rollback to anchor | missing_restore:", len(miss_rb), "missing_to_ref:", len(miss_ref))
                change_num -= 1

            wandb.log(
                {
                    'anchor/change_num': change_num,
                    'eval/valid_acc': mean_acc,
                    'eval/ref_valid_acc': mean_ref_acc,
                    'anchor/delta_acc': diff,
                },
                step=global_step,
            )

    # ---- final test ----
    print(' ---- Final test Start ---- ')
    prompt_queue = queue.get_top_texts()
    prompts = [p[1] for p in prompt_queue]

    final_scores = []
    for prompt in prompts:
        s = evaluation_ii_batch(
            prompt,
            test_dataset,
            target_model,
            target_tokenizer,
            device,
            prompt,
            generation_kwargs,
            args.dataset,
            batch_size=args.eval_batch_size,
        )
        final_scores.append(float(s))

    for (reward, prompt, ep0), s in zip(prompt_queue, final_scores):
        print('prompt :', prompt, '\n', 'score :', s, '\n')

    scores = np.array(final_scores, dtype=float)
    best_i = int(scores.argmax())

    table = wandb.Table(columns=["rank", "train_reward", "epoch", "test_score", "prompt"])
    for rank, (p, sc) in enumerate(zip(prompt_queue, final_scores), start=1):
        train_reward = float(p[0]) if len(p) > 0 else None
        epoch = int(p[2]) if len(p) > 2 else None
        table.add_data(rank, train_reward, epoch, float(sc), p[1])

    best_prompt = prompt_queue[best_i][1]
    best_train_reward = float(prompt_queue[best_i][0])
    best_epoch = int(prompt_queue[best_i][2])

    wandb.log({
        "final/top5_table": table,
        "final_acc": float(scores.max()),
        "final_mean_acc": float(scores.mean()),
        "final/best_acc": float(scores[best_i]),
        "final/best_reward": best_train_reward,
        "final/best_epoch": best_epoch,
        "final/best_prompt": best_prompt,
    })


if __name__ == '__main__':
    main()
