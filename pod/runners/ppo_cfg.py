# SPDX-License-Identifier: Apache-2.0
# Adapted from in-hand-rotation-mjlab, commit 0ab03eb2244b4a1a020d94ef38a4823bb9e15ba0.
# See NOTICE for source paths and modifications.
"""PPO recipe assembled from configs/train.json (dataclass defaults live there)."""

from common.config import load_config
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def cube_yaw_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    params = load_config("train")["ppo"]
    model = dict(
        hidden_dims=tuple(params["hidden_dims"]),
        activation=params["activation"],
        obs_normalization=params["obs_normalization"],
    )
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": params["init_std"],
                "std_type": params["std_type"],
                "std_range": tuple(params["std_range"]),
            },
            **model,
        ),
        critic=RslRlModelCfg(**model),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=params["value_loss_coef"],
            use_clipped_value_loss=params["use_clipped_value_loss"],
            clip_param=params["clip_param"],
            entropy_coef=params["entropy_coef"],
            num_learning_epochs=params["num_learning_epochs"],
            num_mini_batches=params["num_mini_batches"],
            learning_rate=params["learning_rate"],
            schedule=params["schedule"],
            gamma=params["gamma"],
            lam=params["lam"],
            desired_kl=params["desired_kl"],
            max_grad_norm=params["max_grad_norm"],
        ),
        experiment_name=params["experiment_name"],
        logger=params["logger"],
        save_interval=params["save_interval"],
        num_steps_per_env=params["num_steps_per_env"],
        max_iterations=params["max_iterations"],
        clip_actions=params["clip_actions"],
    )
