# Artifact status

This directory contains integrity manifests and a retained audit snapshot from
an earlier 4B experiment. It is versioned so the source release can test its
artifact contracts and preserve provenance gaps explicitly.

The files under `results/` and the historical identifiers containing
`paper_*` do **not** correspond to the current AgentBait manuscript's
Qwen3.5-9B configuration, sample counts, reported values, figures, or tables.
They must not be cited as a reproduction of the current paper.

The current-paper artifact layer remains incomplete until it includes:

- exact 9B resolved training configurations;
- licensed dataset construction manifests and invariant reports;
- public checkpoint locations, revisions, byte counts, and SHA256 values;
- sanitized per-example evaluation outputs;
- deterministic aggregation scripts and current table/figure source data; and
- a claim-to-config-to-checkpoint-to-eval-to-aggregate mapping.

See [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the complete release
boundary.
