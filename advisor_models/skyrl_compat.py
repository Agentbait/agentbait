"""Imports for the single SkyRL revision supported by this release.

The launch scripts verify that ``SKYRL_ROOT`` is a clean checkout at
``4033b9703b06c58067f2ea1d3d2b0ca73c4d227d`` before importing this module.
There is deliberately no legacy-package fallback or config translation here:
API drift must fail loudly instead of changing a training run silently.
"""

from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray


def get_export_runtime_helpers():
    """Return checkpoint-export helpers from the pinned SkyRL revision."""
    from skyrl.backends.skyrl_train.utils.ppo_utils import sync_registries
    from skyrl.train.utils.utils import prepare_runtime_environment

    return sync_registries, prepare_runtime_environment


def get_policy_worker_cls():
    """Return the pinned revision's FSDP policy worker actor."""
    from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import PolicyWorker

    return PolicyWorker


def get_ppo_ray_actor_group_cls():
    """Return the pinned revision's PPO actor group."""
    from skyrl.backends.skyrl_train.workers.worker import PPORayActorGroup

    return PPORayActorGroup


__all__ = [
    "BasePPOExp",
    "RayPPOTrainer",
    "get_export_runtime_helpers",
    "get_policy_worker_cls",
    "get_ppo_ray_actor_group_cls",
    "initialize_ray",
    "validate_cfg",
]
