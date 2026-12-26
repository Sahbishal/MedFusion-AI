# Build status

## Implemented
- Responsive browser dashboard, image upload preview, history/search, specialist queue, model status, setup guide, downloadable reports.
- FastAPI API, SQLite local state and optional PostgreSQL adapter, account registration/login, signed tokens, scrypt passwords, basic role management and audit events.
- Four dataset manifest parsers with exact pixel deduplication, basic group-aware split and corruption handling.
- Experimental shared MedFusion-Net, four baseline architectures, modality class weighting, checkpoint format, mixed precision training, early stopping, calibration, abstention, and Grad-CAM implementation.
- Model-specific testing metrics, training curves recorded to JSON, comparison and ablation runner.
- Source package, local instructions, optional Docker config and test suite.

## Verified in the development environment
- Python source compilation and JavaScript syntax check.
- Four application/data tests pass, one PyTorch tensor shape test skipped because PyTorch is not installed.
- Real medical training and prediction have not been executed; no trained checkpoints or genuine clinical performance figures exist.

## Remaining work, deviations and limitations
- Download datasets and inspect licensing/labels; train and test using PyTorch and suitable compute, then verify checkpoint loading and Grad-CAM with real de-identified research samples.
- Use a validated modality classifier/OOD data before enabling automatic modality identification. Current workflow requires manual confirmation and basic format/variance checks.
- Benchmark latency, parameter counts, calibration, subgroup fairness, external validation and repeated-seed experiments. Do not claim research novelty without literature review.
- UI serves JSON metrics when checkpoint files exist; comprehensive curve/ROC/calibration plot dashboard and cross-experiment UI remain future work.
- Main implementation uses dependency-light vanilla JS and standard SQLite or psycopg PostgreSQL (not React, Tailwind, SQLAlchemy or Alembic). Full production migrations, account recovery, profile settings, retention automation, and operational security work remain.
- Docker and PostgreSQL runtime were not verified in this environment.
- This is an academic starter implementation, not a production medical system.
