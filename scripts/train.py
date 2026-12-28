"""Single-GPU PPO training entry point."""

from utils.runtime import run_entry

if __name__ == "__main__":
    run_entry("training", "utils.ppo_train")
