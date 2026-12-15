# Pilot execution blockers

Audit run: 2026-11-06 (Asia/Shanghai).

- Baseline inference was not started: `data/fashion-iq/json/cap.shirt.val.json`, `data/fashion-iq/image_splits/split.shirt.val.json`, and `data/fashion-iq/images/` are absent.
- Baseline inference was not started: `checkpoints/epoch_30.pt` is absent.
- IVS was not started: PyTorch is `2.12.0+cpu`; CUDA is unavailable and `nvidia-smi` is not present.
- Resource audit: 16.9 GB physical RAM, about 0.62 GB available (96% in use); about 25.6 GB free on the project volume. This is another reason not to attempt local ViT-L/14 full-gallery inference until memory is freed.
- No FashionIQ metrics, attribute counts, manually reviewed cases, reranking effects, or IVS updates were produced. No synthetic data or simulated scores were used.
- `verify_assets.py` completed successfully as an audit and wrote the missing-path details to `asset_audit.json`. Use `run_logged.py` for subsequent stages to retain complete stdout/stderr and exit codes under `results/logs/`.
