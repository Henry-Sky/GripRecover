"""Continuous-yaw PPO evaluation entry point."""

from utils.runtime import run_entry

if __name__ == "__main__":
    run_entry("evaluation", "utils.yaw_eval")
