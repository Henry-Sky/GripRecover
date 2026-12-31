"""PPO training entry point: one GPU by default, multi-GPU via torchrun."""

from common.runtime import run_entry

if __name__ == "__main__":
    run_entry("training", "pod.runners.ppo_train")
