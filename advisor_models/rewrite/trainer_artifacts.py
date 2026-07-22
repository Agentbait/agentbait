"""Rewrite trainer wrapper that emits artifact metadata sidecars."""

from __future__ import annotations

from pathlib import Path

from advisor_models.rewrite.artifacts import (
    is_lora_enabled,
    resolve_backend,
    write_checkpoint_sidecars,
    write_export_sidecars,
)
from advisor_models.rewrite.trainer import RewritePPOTrainer


class RewriteArtifactPPOTrainer(RewritePPOTrainer):
    """Thin wrapper over the existing rewrite trainer that only adds metadata sidecars."""

    def _after_checkpoint_saved(self, checkpoint_path: str) -> None:
        checkpoint_dir = Path(checkpoint_path)
        backend = resolve_backend(self.cfg)
        write_checkpoint_sidecars(
            checkpoint_dir,
            cfg=self.cfg,
            global_step=self.global_step,
            portable_exports={
                "adapter_supported": bool(
                    is_lora_enabled(self.cfg) and backend == "fsdp"
                ),
                "merged_supported": True,
            },
        )
        super()._after_checkpoint_saved(checkpoint_path)

    def save_models(self):
        super().save_models()
        export_dir = (
            Path(self.cfg.trainer.export_path) / f"global_step_{self.global_step}"
        )
        merged_dir = export_dir / "policy"
        adapter_supported = False
        checkpoint_adapter_dir = (
            Path(self.cfg.trainer.ckpt_path)
            / f"global_step_{self.global_step}"
            / "policy"
            / "lora_adapter"
        )
        if checkpoint_adapter_dir.exists() and resolve_backend(self.cfg) == "fsdp":
            adapter_supported = True
        write_export_sidecars(
            export_dir,
            cfg=self.cfg,
            global_step=self.global_step,
            merged_subdir=merged_dir if merged_dir.exists() else None,
            adapter_subdir=None,
            adapter_supported=adapter_supported,
            source_checkpoint_dir=Path(self.cfg.trainer.ckpt_path)
            / f"global_step_{self.global_step}",
        )
