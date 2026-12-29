from pathlib import Path
import os
import sys
import argparse
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
MODEL = "google/gemma-1.1-7b-it"


def main():
    configs = json.loads((ROOT / "experiments.json").read_text(encoding="utf8"))
    parser = argparse.ArgumentParser(description="Run one AERO task family.")
    parser.add_argument("task", choices=configs)
    parser.add_argument("--dataset", help="Run only this dataset instead of the configured list.")
    parser.add_argument("--seed", type=int, help="Use a single seed.")
    parser.add_argument("--budget", type=int, help="Positive CR pull count per candidate pool.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without loading models.")
    args = parser.parse_args()
    config = configs[args.task]
    options = config["args"].copy()
    if args.budget is not None:
        if args.budget <= 0:
            parser.error("--budget must be positive")
        options["cr_total_budget"] = args.budget
    if options.get("cr_total_budget") is None:
        parser.error("Specify --budget for this task. Check the experiment records for the pull count.")
    datasets = [args.dataset] if args.dataset else config["datasets"]
    seeds = [args.seed] if args.seed is not None else config["seeds"]
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("WANDB_PROJECT", "AERO")
    if args.task == "bigbench_classification":
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    home = Path(env.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    options.update(agent_model=env.get("AGENT_MODEL", MODEL),
                   target_model=env.get("TARGET_MODEL", MODEL),
                   cache_dir=env.get("HF_HUB_CACHE", str(home / "hub")))
    for seed in seeds:
        for dataset in datasets:
            cmd = [sys.executable, "-m", "aero.tasks." + args.task,
                   "--dataset", dataset, "--seed", str(seed)]
            for key, value in options.items():
                cmd.extend(["--" + key, str(value)])
            print(shlex.join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
