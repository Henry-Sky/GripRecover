"""Policy playback entry point."""

from common.runtime import run_entry

if __name__ == "__main__":
    run_entry("playback", "pod.runners.ppo_play")
