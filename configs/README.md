# Configuration files

Two executable software-smoke configurations are committed:

- `smoke.json`: deterministic synthetic data, used by default for local and CI training checks.
- `reference-smoke.json`: the pinned 256-row CIC-IDS2017-derived subset, requiring explicit real-data approval and exact manifest/CSV hash validation. The CSV itself is not committed.

Both configure a supervised flattened-sequence MLP and a simplified temporal latent-prediction arm. They are smoke configs, not approved or frozen research-experiment configs. The `planned:configs/...` values in `artifacts/experiments.yaml` remain deliberate draft pointers.

Before freezing a research card, replace each planned pointer with a reviewed configuration containing the model, preprocessing, sequence windows, hyperparameters, training budget, hardware, software environment, split manifest, and validation-only threshold rule. Use representative approved data, multiple seeds, and capacity/compute-matched baselines. Never tune on the final test set.

See `docs/prototype-runbook.md` for exact bootstrap, training, reference-approval, evaluation, and comparison commands.
