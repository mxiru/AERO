# AERO

**Adaptive Evaluation for Reliable Optimization in RL-Based Automatic Prompt Optimization**  
Xiru Ma, Wei Wang, Di Qiao, Zhuobing Jiang · APWeb-WAIM 2026

When only a few examples are available for evaluating each prompt, a high score can reflect an easy sample. AERO allocates more evaluations to promising prompts and accounts for unequal evidence during policy optimization.

## Method

1. [Continuous Rejects](aero/continuous_rejects.py) allocates a shared evaluation budget across candidate prompts. Rejected candidates keep their observed rewards.
2. [Evidence-weighted PPO](aero/tasks/classification.py) uses the available evidence to scale each candidate's contribution to the policy update.

This release contains the main training tasks. It excludes standalone baselines, budget sweeps and analysis scripts.

## Quick start

Preview the RTE command with Python 3.11. This step requires no model weights or third-party packages.

```bash
python run.py classification --dry-run
```

For training, use a suitable GPU environment with access to [Gemma](https://huggingface.co/google/gemma-1.1-7b-it). The default agent and target are both Google Gemma 1.1 7B IT. Keep credentials outside this repository.

```bash
python -m pip install -r requirements.txt
hf auth login
python run.py classification --dataset rte --seed 44
```

The last command launches a full training run. Set AGENT_MODEL and TARGET_MODEL to change models. W&B logging defaults to disabled.

## Main experiments

Choose a task below. [experiments.json](experiments.json) lists the datasets, seeds and training arguments. Without a dataset or seed override, the runner processes all configured combinations for that task.

| Task | Example command |
| --- | --- |
| [Text classification](aero/tasks/classification.py) | python run.py classification |
| [Instruction Induction](aero/tasks/induction.py) | python run.py induction --dataset antonyms |
| [Multiple-choice QA](aero/tasks/qa.py) | python run.py qa --dataset high_school_world_history |
| [BIG-Bench classification](aero/tasks/bigbench_classification.py) | python run.py bigbench_classification |
| [BIG-Bench generation](aero/tasks/bigbench_generation.py) | python run.py bigbench_generation --budget 16 --dry-run |

For Instruction Induction and BIG-Bench, prepare the [Automatic Prompt Engineer](https://github.com/keirp/automatic_prompt_engineer) data under the repository root. Check for the following directories before training.

- automatic_prompt_engineer/experiments/data/instruction_induction/raw/induce/
- automatic_prompt_engineer/experiments/data/instruction_induction/raw/execute/
- automatic_prompt_engineer/data/bigbench-ii/

**Budget units.** The budget counts pulls across a pool of candidates. Each pull evaluates a batch. Batch sizes vary across tasks. QA uses automatic allocation by default. BIG-Bench generation requires an explicit positive budget because its previous launcher disabled adaptive evaluation. The 16 above is an example for previewing the command. Verify the settings against experiment records before comparing paper results.

## Acknowledgments

The training code builds on [StablePrompt](https://github.com/kmc0207/Stableprompt). Several tasks use data from [Automatic Prompt Engineer](https://github.com/keirp/automatic_prompt_engineer).
