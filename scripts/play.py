"""Policy playback entry point."""

from utils.runtime import run_entry

if __name__ == "__main__":
    run_entry("playback", "utils.ppo_play")
