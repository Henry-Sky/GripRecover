"""Continuous-yaw PPO evaluation entry point."""

from common.runtime import run_entry

if __name__ == "__main__":
    run_entry("evaluation", "pod.runners.yaw_eval")
