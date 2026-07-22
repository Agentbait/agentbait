"""
python -m advisor_models.rewrite.entrypoints.main_standalone key=value ...
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from advisor_models.rewrite.runner import RewriteRunSpec, launch_rewrite_training
from advisor_models.rewrite.skyrl_config import RewriteSkyRLTrainConfig

RUN_SPEC = RewriteRunSpec(
    policy_role="rewriter",
    rewriter_mode="standalone",
    env_id="rewrite_standalone",
    env_entrypoint="advisor_models.rewrite.envs.standalone:RewriteStandaloneEnv",
)


def main(argv: Sequence[str] | None = None) -> None:
    cfg = RewriteSkyRLTrainConfig.from_cli_overrides(
        list(sys.argv[1:] if argv is None else argv)
    )
    launch_rewrite_training(cfg, RUN_SPEC)


if __name__ == "__main__":
    main()
