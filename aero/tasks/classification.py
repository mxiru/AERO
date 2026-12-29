"""AERO for classification."""

import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
import argparse
import numpy as np
import wandb
import copy
import random
import heapq
from aero import utils
from aero.data import load_all_dataset, dataset_dicts, load_qa_dataset, qa_dicts, load_generation_dataset
from peft import LoraConfig
from datasets import Dataset
import os
from datetime import datetime

from aero.continuous_rejects import ContinuousRejects


def _apply_sample_weights_to_advantages(advantages: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Multiply per-sample weights into advantages (policy-gradient signal) only.

    - Does NOT change rewards/returns -> critic/value loss remains unchanged.
    - We broadcast weights to match advantages' shape.
    """
    if weights is None:
        return advantages
    if not torch.is_tensor(advantages):
        return advantages
    w = weights
    if w.device != advantages.device:
        w = w.to(advantages.device)
    if w.dtype != advantages.dtype:
        w = w.to(dtype=advantages.dtype)
    # weights expected shape: [batch]; broadcast over remaining dims
    while w.dim() < advantages.dim():
        w = w.unsqueeze(-1)
    return advantages * w


def _enable_policy_only_weighted_ppo(ppo_trainer) -> None:
    """Monkey-patch TRL PPOTrainer to apply weights ONLY to advantages.

    We patch a method that computes advantages and returns them to the PPO update.
    This keeps critic training targets (returns/value targets) unchanged.

    We store current per-sample weights in:
        ppo_trainer._policy_sample_weights : torch.Tensor or None
    """
    import inspect

    # Try common TRL method names across versions.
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

                # 确认每次 step 都真的拿到了权重
                print("[POLICY-WEIGHT] applied, w_mean=", float(w.mean()))

                # TRL `PPOTrainer.compute_advantages` returns (values, advantages, returns).
                # Some forks return (advantages, returns). Support both.
                if isinstance(out, tuple):
                    if len(out) >= 3:
                        values, adv, ret = out[0], out[1], out[2]
                        adv = _apply_sample_weights_to_advantages(adv, w)
                        return (values, adv, ret) + out[3:]
                    if len(out) >= 2:
                        adv, ret = out[0], out[1]
                        adv = _apply_sample_weights_to_advantages(adv, w)
                        return (adv, ret) + out[2:]
                # Some versions may return dict
                if isinstance(out, dict) and "advantages" in out:
                    new_out = dict(out)
                    new_out["advantages"] = _apply_sample_weights_to_advantages(new_out["advantages"], w)
                    return new_out
                return out

            # 替换方法（这一步让 wrapper 生效）
            setattr(ppo_trainer, name, wrapped)
            setattr(ppo_trainer, "_policy_weight_hook", name)
            return

    # If we cannot find a suitable hook, fail loudly (avoid silently reverting to reward-weighting).
    raise RuntimeError(
        "Policy-only weighting requires a PPOTrainer advantage hook (compute_advantages/get_advantages). "
        "Your installed TRL version does not expose a compatible method name. "
        "Please open trl.trainer.ppo_trainer.PPOTrainer source and tell me the method that computes advantages/returns."
    )


def _set_policy_sample_weights(ppo_trainer, weights_np) -> None:
    """Set per-sample weights for the next PPO step (None disables)."""
    if weights_np is None:
        setattr(ppo_trainer, "_policy_sample_weights", None)
        return

    w = torch.tensor(np.asarray(weights_np, dtype=np.float32))
    # move to trainer device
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
    parser.add_argument('--target_model', type=str, default='google/gemma-1.1-7b-it')
    parser.add_argument('--agent_model', type=str, default='google/gemma-1.1-7b-it')
    parser.add_argument('--task', type=str, default='classification')
    parser.add_argument('--dataset', type=str, default='sst2')
    parser.add_argument(
        '--verbalizer',
        type=str,
        nargs='+',
        default=None
    )
    parser.add_argument('--cache_dir', type=str, default=os.getenv('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub')))
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_prompt_length', type=int, default=150)
    parser.add_argument('--train_data_per_labels', type=int, default=16)
    parser.add_argument('--num_example', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--meta_prompt', type=str,
                        default='''I gave a friend an instruction and five inputs. 
                        The friend read the instruction and wrote an output for every one of the inputs.
                        Here are the input-output pairs: \n
                        ''', )
    parser.add_argument('--prompt_per_example', type=int, default=4)
    parser.add_argument('--update_term', type=int, default=5)
    parser.add_argument('--update_threshold', type=float, default=0.05)
    parser.add_argument('--num_test_example', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rollback_threshold', type=float, default=0.1)

    # -------- CR (fixed-budget allocation inside each prompt pool; 0 means disabled) --------
    parser.add_argument('--cr_total_budget', type=int, default=0)
    parser.add_argument('--cr_eval_batch_size', type=int, default=4)
    parser.add_argument('--cr_eval_split', type=str, default='train')  # train / validation
    parser.add_argument('--cr_good_m', type=int, default=2)
    parser.add_argument('--cr_min_reject_pulls', type=int, default=2)
    parser.add_argument('--cr_early_stop', action='store_true')
    parser.add_argument('--cr_train_on_active', action='store_true')
    parser.add_argument('--cr_log_every', type=int, default=0)
    parser.add_argument('--cr_weight_mode', type=str,
                        default='none')  # none / unweighted / beta / se / hoeffding / bernstein

    parser.add_argument('--cr_weight_temp', type=float, default=1.0)

    # ---- WeightedPPO (confidence) via CR-style G(beta) shape ----
    parser.add_argument('--cr_gbeta_power', type=float, default=0.5)
    parser.add_argument('--cr_gbeta_clip_min', type=float, default=0.5)
    parser.add_argument('--cr_gbeta_clip_max', type=float, default=2.0)
    args = parser.parse_args()
    return args


def build_verbalizer_list(train_dataset, verbalizer_dict):
    """
    train_dataset: datasets.Dataset (train split)
    verbalizer_dict: 可能是 {0:"no",1:"yes"} 或 {"entailment":"yes", ...} 这种
    返回：按 label_id 顺序排列的 list[str]，用于 evaluation_* 系列函数
    """
    # 取数据集 label 的顺序（最可靠）
    label_names = None
    try:
        label_names = train_dataset.features[
            "label"].names  # e.g. ['negative','positive'] or ['entailment','neutral','contradiction']
    except Exception:
        pass

    keys = list(verbalizer_dict.keys())

    # Case A: verbalizer 用 int key：{0:...,1:...,2:...}
    if all(isinstance(k, int) for k in keys):
        max_k = max(keys)
        # 要求连续 0..C-1，否则直接报错（避免 silent bug）
        missing = [i for i in range(max_k + 1) if i not in verbalizer_dict]
        if missing:
            raise ValueError(f"verbalizer_dict int keys not contiguous, missing {missing}. keys={sorted(keys)}")
        return [verbalizer_dict[i] for i in range(max_k + 1)]

    # Case B: verbalizer 用 label name key：{'entailment':..., 'neutral':...}
    if label_names is not None and all(isinstance(k, str) for k in keys):
        missing = [name for name in label_names if name not in verbalizer_dict]
        if missing:
            raise ValueError(
                f"verbalizer_dict missing label names {missing}. label_names={label_names} keys={sorted(keys)}")
        return [verbalizer_dict[name] for name in label_names]

    # Fallback（不推荐，但至少不崩）
    return [verbalizer_dict[k] for k in sorted(keys)]


def main():
    args = parser_args()

    # 新增 --seed，并设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = 'cuda:0'
    # wandb.init(project='algprompt_' +args.task + '_' + args.dataset, 
    #            config=args,
    #            name = args.task + '_' + args.dataset + '_' + args.agent_model + '_' + args.target_model)

    project = os.getenv("WANDB_PROJECT", "AERO")
    entity = os.getenv("WANDB_ENTITY", None)
    run_mode = getattr(args, "cr_weight_mode", "weighted_ppo")
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"{args.task}"
        f"_{run_mode}_{args.dataset}"
        f"_seed{args.seed}"
        f"_{args.agent_model}_{args.target_model}"
        f"_K{args.prompt_per_example}_bs{args.batch_size}"
        f"_{run_ts}"
    )
    # group：用于把“同一配置的不同 seed”聚在一起（不要放 seed / 时间戳）
    group_name = (
        f"{args.task}"
        f"_{run_mode}_{args.dataset}"
        f"_{args.agent_model}_{args.target_model}"
        f"_K{args.prompt_per_example}_bs{args.batch_size}"
    )
    wandb.init(
        project=project,
        entity=entity,
        config=vars(args),  # 比 config=args 更稳（可序列化）
        name=run_name,
        group=group_name,
        tags=[
            args.task,
            run_mode,  # 关键：一眼区分 baseline / cr_only / weighted_ppo
            args.agent_model,
            args.target_model,
            f"K{args.prompt_per_example}",
            f"bs{args.batch_size}",
            f"seed{args.seed}",
            f"ds_{args.dataset}",
        ],
    )

    if args.task == 'classification':
        dataset = load_all_dataset(args.dataset)
        train_dataset = dataset[0]
        test_dataset = dataset[2]
        # test_dataset = utils.create_balanced_subset(test_dataset,100)
        if args.verbalizer is None:
            verbalizer = dataset_dicts(args.dataset)
        num_labels = len(verbalizer)
        train_dataset, validation_dataset = utils.create_balanced_subset_and_validation(train_dataset,
                                                                                        args.train_data_per_labels * num_labels,
                                                                                        )
    elif args.task == 'qa':
        dataset = load_qa_dataset(args.dataset)
        train_dataset = dataset[0]
        test_dataset = dataset[2]
        test_dataset = utils.create_balanced_subset(test_dataset, 100)
        if args.verbalizer is None:
            verbalizer = qa_dicts()
        num_labels = len(verbalizer)
        validation_dataset = train_dataset

    elif args.task == 'generation':
        dataset = load_generation_dataset(args.dataset)
        train_dataset = dataset[0]
        test_dataset = dataset[2]
        test_dataset = utils.create_balanced_subset(test_dataset, 100)
        verbalizer = None
        validation_dataset = train_dataset

    # ---- Build verbalizer_list in label-id order (for reproducible eval/reward) ----
    if verbalizer is not None:
        verbalizer_list = build_verbalizer_list(train_dataset, verbalizer)
        print(f"[{args.dataset}] verbalizer_list =", verbalizer_list)
    else:
        verbalizer_list = None

    # make dataloader
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # ----- CR eval dataloader (optional) -----
    cr_eval_dataloader = None
    cr_eval_iter = None
    if args.cr_total_budget is not None and args.cr_total_budget > 0:
        if ContinuousRejects is None:
            raise ImportError("ContinuousRejects import failed. Please check aero path.")
        if args.cr_eval_split == 'train':
            cr_eval_dataset = train_dataset
        else:
            cr_eval_dataset = validation_dataset
        cr_eval_dataloader = DataLoader(cr_eval_dataset, batch_size=args.cr_eval_batch_size, shuffle=True)
        cr_eval_iter = iter(cr_eval_dataloader)

    print('train_data_size', len(train_dataset))
    print('test_data_size', len(test_dataset))
    # load agent model
    config = PPOConfig(
        model_name=args.agent_model,
        learning_rate=1e-5,
        batch_size=args.prompt_per_example,
        mini_batch_size=args.prompt_per_example,
        log_with='wandb',
        vf_coef=0.1,  # value loss coefficient
        gamma=1.0,  # discount factor
        lam=0.95,  # GAE lambda
        cliprange=0.2,  # clipping range
        cliprange_value=0.2,  # 建议一起设，避免 value 端不一致
    )
    # print("PPOConfig:", config)
    # print("PPOConfig 参数 :", config.__dict__)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    agent_tokenizer = AutoTokenizer.from_pretrained(args.agent_model, cache_dir=args.cache_dir)
    agent_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.agent_model,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        peft_config=lora_config,
        cache_dir=args.cache_dir
    )
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.agent_model,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        peft_config=lora_config,
        cache_dir=args.cache_dir
    )
    agent_tokenizer.pad_token = agent_tokenizer.eos_token
    ppo_trainer = PPOTrainer(config, agent_model, ref_model, agent_tokenizer)
    # ---- Enable policy-only weighting (advantages-only); value loss remains unchanged ----
    _enable_policy_only_weighted_ppo(ppo_trainer)
    print("hook:", getattr(ppo_trainer, "_policy_weight_hook", None))
    print("compute_advantages:", ppo_trainer.compute_advantages)

    # load target model
    target_tokenizer = AutoTokenizer.from_pretrained(args.target_model, cache_dir=args.cache_dir)
    target_model = AutoModelForCausalLM.from_pretrained(args.target_model,
                                                        cache_dir=args.cache_dir,
                                                        torch_dtype=torch.bfloat16,
                                                        device_map='auto')
    target_model.config.pad_token_id = target_tokenizer.eos_token_id
    target_tokenizer.pad_token = target_tokenizer.eos_token

    # generation kwargs setting
    generation_kwargs = {
        "top_k": 0.0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": agent_tokenizer.eos_token_id,
        "max_new_tokens": args.max_prompt_length,
        "min_length": -1,
    }
    # setting verbalizer ids (single-token): not used downstream; keep as None to avoid extra deps
    verbalizer_ids = None
    queue = utils.TopAccuracyTextsNoDuplicates(max_size=5)
    change_num = 0

    # ================= Bugfix#1: ref_model update/rollback should COPY weights, not alias objects =================
    # Use an anchor snapshot of trainable params (LoRA + value head) and copy tensors into ref_model.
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

    # init anchor from current model
    ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)

    # freeze ref once (KL anchor)
    u_ref.eval()
    for p in u_ref.parameters():
        p.requires_grad_(False)

    # start training
    global_step = 0
    for ep in tqdm(range(args.epochs)):
        max_total_loss = 0
        min_total_loss = 0
        mean_total_loss = 0
        sum_total_loss = 0

        for batch in train_dataloader:
            inputs = batch['text']
            labels = batch['label']
            examples = utils.got_example(validation_dataset, verbalizer, shot=args.num_example)
            with torch.no_grad():

                query_text = [
                    {"role": "user", "content": args.meta_prompt + '\n' + examples},
                    {"role": "assistant", "content": "The Instruction is : "}
                ]

                query_encoded = agent_tokenizer.apply_chat_template(
                    query_text,
                    return_tensors='pt'
                ).view(-1).to(device)

                response_tensors = ppo_trainer.generate(
                    query_encoded,
                    **generation_kwargs,
                    return_prompt=False,
                    num_return_sequences=args.prompt_per_example
                )

                used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]

            # 나온 프롬프트 중 너무 길이가 짧은게 많으면 종료
            if sum([len(p) for p in used_prompt]) < args.prompt_per_example * 10:
                break

            rewards = []
            losses = []
            # ---- weight logging (does NOT affect training) ----
            weight_metrics = {}

            # ====== CR inside each prompt pool (optional; cr_total_budget<=0 keeps baseline) ======
            cr_metrics = {}
            if args.cr_total_budget is None or args.cr_total_budget <= 0:
                new_dict = {
                    'text': inputs,
                    'label': labels
                }
                new_ds = Dataset.from_dict(new_dict)
                with torch.no_grad():
                    accuracys, softmax_diff = utils.evaluation_sd(
                        used_prompt,
                        new_ds,
                        target_model,
                        target_tokenizer,
                        'cuda:0',
                        verbalizer_list,
                    )
                rewards = [0.01 * softmax_diff[i] + 30 * accuracys[i] for i in range(len(used_prompt))]
                np_rewards = np.array(rewards)
                np_acc = np.array(accuracys)
                # weight stats: baseline branch -> all ones
                weight_metrics = {
                    'weight/mode': 0.0,
                    'weight/mean': 1.0,
                    'weight/min': 1.0,
                    'weight/max': 1.0,
                    'reward/base_mean': float(np.mean(np_rewards)),
                    'reward/base_min': float(np.min(np_rewards)),
                    'reward/base_max': float(np.max(np_rewards)),
                }
                rewards = [torch.tensor(reward) for reward in rewards]
                for i in range(len(rewards)):
                    print('reward : ', rewards[i].item(), 'acc :', accuracys[i], ' prompt : ', used_prompt[i], '\n')
                    queue.add(rewards[i].item(), used_prompt[i], ep)
                bs = len(np_rewards)
                # print([query_encoded.view(-1) for i in range(bs)],response_tensors,[torch.tensor(reward) for reward in rewards])
                _set_policy_sample_weights(ppo_trainer, None)
                stats = ppo_trainer.step([query_encoded.view(-1) for i in range(bs)],
                                         [response for response in response_tensors],
                                         rewards)
            else:
                # ---- Fixed-budget ContinuousRejects over the K prompts ----
                K = len(used_prompt)
                bandit = ContinuousRejects(num_arms=K, T=args.cr_total_budget)

                # (Optional) keep track of acc/sd (mean over pulls)
                acc_sum = np.zeros(K, dtype=np.float64)
                sd_sum = np.zeros(K, dtype=np.float64)

                for t in range(args.cr_total_budget):
                    # choose next arm
                    arm = bandit.choose_action()

                    # get one eval batch from the CR stream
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
                        _accs, _sds = utils.evaluation_sd(
                            [used_prompt[arm]],
                            eval_ds,
                            target_model,
                            target_tokenizer,
                            'cuda:0',
                            verbalizer_list,
                        )
                    acc = float(_accs[0])
                    sd = float(_sds[0])
                    reward = 0.01 * sd + 30 * acc

                    # bandit update (use your modified good-m rule if available)
                    if hasattr(bandit, "update_good_m"):
                        bandit.update_good_m(
                            arm,
                            reward,
                            good_m=args.cr_good_m,
                            min_reject_pulls=args.cr_min_reject_pulls,
                        )
                    else:
                        bandit.update(arm, reward)

                    acc_sum[arm] += acc
                    sd_sum[arm] += sd

                    if args.cr_log_every is not None and args.cr_log_every > 0 and (t + 1) % args.cr_log_every == 0:
                        active_n = len(getattr(bandit, 'active_arms', []))
                        rejected_n = len(getattr(bandit, 'non_active_arms', []))
                        best_arm = bandit.best_arm()
                        print(
                            f"[CR] step {t + 1}/{args.cr_total_budget} | "
                            f"last_arm={arm} reward={reward:.4f} acc={acc:.3f} sd={sd:.3f} | "
                            f"active={active_n} rejected={rejected_n} | "
                            f"best_arm={best_arm} best_mean={bandit.sample_mean[best_arm]:.4f}"
                        )

                    if args.cr_early_stop and hasattr(bandit, 'active_arms') and len(bandit.active_arms) == 1:
                        break

                mean_rewards = bandit.sample_mean.astype(np.float64)
                num_pulls = bandit.num_pulls.astype(np.float64)

                denom = np.maximum(num_pulls, 1.0)
                acc_est = acc_sum / denom
                sd_est = sd_sum / denom

                active_arms = getattr(bandit, 'active_arms', np.arange(K))
                if len(active_arms) == 0:
                    active_arms = np.arange(K)

                if args.cr_train_on_active:
                    arms_to_train = list(active_arms)
                else:
                    arms_to_train = list(range(K))

                # 用 acc_est / sd_est 恢复“原始 reward 定义”
                base_rewards_all = (30.0 * acc_est + 0.01 * sd_est).astype(np.float64)
                mode = str(args.cr_weight_mode).lower()
                reward_weight_pairs = bandit.get_reward_weight_pairs(
                    base_rewards_all,
                    mode=mode,
                    alpha=args.cr_gbeta_power,
                    w_min=args.cr_gbeta_clip_min,
                    w_max=args.cr_gbeta_clip_max,
                    delta=0.05,
                    reward_min=float(np.min(base_rewards_all)),
                    reward_max=float(np.max(base_rewards_all)),
                )

                selected_pairs = [reward_weight_pairs[i] for i in arms_to_train]
                base_rewards = np.array([float(x[0]) for x in selected_pairs], dtype=np.float64)
                policy_weights = np.array([float(x[1]) for x in selected_pairs], dtype=np.float64)

                # keep same downstream variable names as baseline
                accuracys = [float(acc_est[i]) for i in arms_to_train]
                softmax_diff = [float(sd_est[i]) for i in arms_to_train]

                # ---- weight stats (does NOT affect training) ----
                mode_id_map = {
                    'none': 0,
                    'unweighted': 0,
                    'appo': 0,
                    'beta': 4,
                    'se': 5,
                    'hoeffding': 6,
                    'bernstein': 7,
                }
                mode_id = float(mode_id_map.get(mode, -1))
                weight_metrics = {
                    'weight/mode': mode_id,
                    'weight/mean': float(np.mean(policy_weights)),
                    'weight/min': float(np.min(policy_weights)),
                    'weight/max': float(np.max(policy_weights)),
                    'reward/base_mean': float(np.mean(base_rewards)),
                    'reward/base_min': float(np.min(base_rewards)),
                    'reward/base_max': float(np.max(base_rewards)),
                }

                rewards = [torch.tensor(float(r)) for r in base_rewards]
                np_rewards = base_rewards

                np_acc = np.array(accuracys, dtype=np.float64)

                for j, arm in enumerate(arms_to_train):
                    print('reward : ', rewards[j].item(), 'acc :', accuracys[j], ' prompt : ', used_prompt[arm], '\n')
                    queue.add(rewards[j].item(), used_prompt[arm], ep)

                bs = len(np_rewards)
                _set_policy_sample_weights(ppo_trainer, policy_weights)
                stats = ppo_trainer.step(
                    [query_encoded.view(-1) for i in range(bs)],
                    [response_tensors[arm] for arm in arms_to_train],
                    rewards
                )
                _set_policy_sample_weights(ppo_trainer, None)

                # CR logs (merged into wandb log_dict below)
                cr_metrics = {
                    'cr/K': int(K),
                    'cr/B': int(args.cr_total_budget),
                    'cr/active_n': int(len(active_arms)),
                    'cr/num_pulls_mean': float(np.mean(num_pulls)),
                    'cr/num_pulls_max': float(np.max(num_pulls)),
                    'cr/mean_reward_pool_mean': float(np.mean(mean_rewards)),
                    'cr/mean_reward_pool_max': float(np.max(mean_rewards)),
                }
            # 打印 stats 的结构
            # if global_step == 0:
            #     print("PPO stats type:", type(stats))
            #     print("PPO stats keys:", list(stats.keys()))
            #     for k, v in stats.items():
            #         if isinstance(v, dict):
            #             print("  dict key:", k, "->", list(v.keys())[:30])
            #         else:
            #             print(" ", k, type(v), "shape" if torch.is_tensor(v) else "")

            # rewards = torch.stack(rewards)
            # mean_reward = torch.mean(rewards)
            # max_reward = torch.max(rewards)

            # wandb.log({
            #     'rewards' : rewards,
            #     'mean_reward' : mean_reward,
            #     'max_reward' : max_reward,
            # })

            # -------- 1) 标量化：reward / acc / softmax_diff --------
            r = torch.stack(rewards).detach().float().cpu()  # [K]
            acc_t = torch.tensor(accuracys, dtype=torch.float32)  # [K]
            sd_t = torch.tensor(softmax_diff, dtype=torch.float32)  # [K]

            def _to_float(v):
                import numpy as np
                import torch
                if v is None:
                    return None
                if isinstance(v, (float, int, np.floating, np.integer)):
                    return float(v)
                if isinstance(v, np.ndarray):
                    # stats 里很多是 ndarray：取单值或均值
                    if v.size == 0:
                        return None
                    return float(v.item()) if v.size == 1 else float(v.mean())
                if torch.is_tensor(v):
                    if v.numel() == 0:
                        return None
                    return float(v.detach().cpu().item()) if v.numel() == 1 else float(
                        v.detach().cpu().float().mean().item())
                return None

            # -------- 2) 只保留“必要记录” --------
            # (A) 论文 Figure 7：mean reward + value loss（按 step）
            mean_reward = float(r.mean().item())
            value_loss = _to_float(stats.get("ppo/loss/value"))

            # (B) PPO 稳定性诊断：KL / entropy / clipfrac / approxkl
            kl = _to_float(stats.get("objective/kl"))
            entropy = _to_float(stats.get("ppo/policy/entropy")) or _to_float(stats.get("objective/entropy"))
            clipfrac = _to_float(stats.get("ppo/policy/clipfrac"))
            approxkl = _to_float(stats.get("ppo/policy/approxkl"))

            # (C) reward 组成（排查尺度/是否和论文一致）
            acc_mean = float(acc_t.mean().item())
            sd_mean = float(sd_t.mean().item())

            log_dict = {
                # 位置/横轴信息（用 global_step 做横轴最清晰）
                "train/epoch": int(ep),
                "train/bs_prompts": int(bs),

                # Figure 7 对齐命名（推荐）
                "paper/mean_reward": mean_reward,
                "paper/value_loss": value_loss,

                # PPO 稳定性（最关键的 4 个）
                "ppo/objective/kl": kl,
                "ppo/policy/entropy": entropy,
                "ppo/policy/clipfrac": clipfrac,
                "ppo/policy/approxkl": approxkl,

                # reward 组成（最少留这两个就够 debug）
                "train/acc_mean": acc_mean,
                "train/sd_mean": sd_mean,
            }

            # 可选：如果你还想保留“best/ max”但不想直方图（省空间）
            # log_dict["train/max_reward"] = float(r.max().item())
            log_dict.update(cr_metrics)
            log_dict.update(weight_metrics)

            wandb.log(log_dict, step=global_step)
            global_step += 1

        # reference model update
        if ep % args.update_term == 0 and ep != 0:
            response_tensors, ref_response_tensors = ppo_trainer.generate(query_encoded.view(-1), **generation_kwargs,
                                                                          return_prompt=False,
                                                                          num_return_sequences=args.prompt_per_example,
                                                                          generate_ref_response=True)
            used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
            ref_used_prompt = [agent_tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in
                               ref_response_tensors]
            acc = utils.evaluation(
                used_prompt,
                validation_dataset,
                target_model,
                target_tokenizer,
                device,
                verbalizer_list,
            )
            ref_acc = utils.evaluation(
                ref_used_prompt,
                validation_dataset,
                target_model,
                target_tokenizer,
                device,
                verbalizer_list,
            )
            print('acc : ', acc)
            print('ref_acc : ', ref_acc)
            mean_acc = np.mean(np.array(acc))
            mean_ref_acc = np.mean(np.array(ref_acc))
            diff = mean_acc - mean_ref_acc
            if diff > args.update_threshold:
                # accept: update anchor snapshot and copy model->ref_model weights (no aliasing)
                u_model = _unwrap(ppo_trainer, ppo_trainer.model)
                u_ref = _unwrap(ppo_trainer, ppo_trainer.ref_model)
                ANCHOR_SNAP = snapshot_trainables(u_model, TRAINABLE_NAMES)
                with torch.no_grad():
                    miss_ref = copy_trainables(u_model, u_ref, TRAINABLE_NAMES)
                u_ref.eval()
                print('update ref/anchor | missing_to_ref:', len(miss_ref))
                change_num += 1
            elif diff < -args.rollback_threshold:
                # reject: rollback model to anchor snapshot; keep ref aligned to anchor
                u_model = _unwrap(ppo_trainer, ppo_trainer.model)
                u_ref = _unwrap(ppo_trainer, ppo_trainer.ref_model)
                with torch.no_grad():
                    miss_rb = restore_trainables(u_model, ANCHOR_SNAP)
                    miss_ref = copy_trainables(u_model, u_ref, TRAINABLE_NAMES)
                u_model.train()
                # reset optimizer state after hard rollback
                ppo_trainer.optimizer.state.clear()
                ppo_trainer.optimizer.zero_grad(set_to_none=True)
                print('rollback to anchor | missing_restore:', len(miss_rb), 'missing_to_ref:', len(miss_ref))
                change_num -= 1
            else:
                change_num = change_num
            # if change_num < 0 :
            #     change_num = 0
            wandb.log({
                'anchor/change_num': change_num,
                'eval/valid_acc': mean_acc,
                'eval/ref_valid_acc': mean_ref_acc,
                "anchor/delta_acc": diff,
            }, step=global_step)

    print('Final test Start')
    prompt_queue = queue.get_top_texts()
    prompts = [prompt[1] for prompt in prompt_queue]
    new_acc = utils.evaluation(
        prompts,
        test_dataset,
        target_model,
        target_tokenizer,
        device,
        verbalizer_list,
    )
    for i in range(len(prompt_queue)):
        print('prompt : ', prompt_queue[i][1], 'acc : ', new_acc[i])

    # max_new_acc = np.max(np.array(new_acc))
    # wandb.log({
    #     'final_acc' : max_new_acc,
    #     'final_mean_acc' : np.mean(np.array(new_acc))
    # })

    acc_arr = np.array(new_acc, dtype=float)
    best_i = int(acc_arr.argmax())

    # 1) 把 Top-5 的详细信息写入 Table
    table = wandb.Table(columns=["rank", "reward", "epoch", "test_acc", "prompt"])
    for rank, (p, acc) in enumerate(zip(prompt_queue, new_acc), start=1):
        reward = float(p[0]) if len(p) > 0 else None
        epoch = int(p[2]) if len(p) > 2 else None
        table.add_data(rank, reward, epoch, float(acc), p[1])

    # 2) 额外写入 “best prompt” 的追溯信息（最常用）
    best_reward = float(prompt_queue[best_i][0]) if len(prompt_queue[best_i]) > 0 else None
    best_epoch = int(prompt_queue[best_i][2]) if len(prompt_queue[best_i]) > 2 else None
    best_prompt = prompt_queue[best_i][1]

    wandb.log({
        "final/top5_table": table,

        "final_acc": float(acc_arr.max()),
        "final_mean_acc": float(acc_arr.mean()),

        "final/best_acc": float(acc_arr[best_i].item()),
        "final/best_reward": best_reward,
        "final/best_epoch": best_epoch,
        "final/best_prompt": best_prompt,
    })


if __name__ == '__main__':
    main()
