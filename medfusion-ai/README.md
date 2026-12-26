# MedFusion AI

**An explainable modality-adaptive deep learning research platform for multi-disease medical image classification.**

MedFusion-Net is an experimental neural network, not a proven novel algorithm or clinically validated diagnostic device. Use publicly available, authorized, de-identified medical images only. No trained checkpoints, medical datasets, research metrics or clinical claims are included.

## Quick start (Windows, macOS, Linux)

Install Python 3.11 or 3.12 and unzip this project. In the project directory:



```bash
python -m venv .venv
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. API docs: **http://127.0.0.1:8000/docs**. Sign in using the account button and register a local research account. The interface works before training; the Analyze button remains disabled while the relevant model is unavailable. The hosted static preview is intentionally disconnected from the Python backend and does not transmit selected images.

Default database is local SQLite under .state/. The included PostgreSQL Docker configuration is optional. Set MEDFUSION_SECRET to a long randomly generated secret to preserve tokens across server restarts (without it an ephemeral secret is generated). Set MEDFUSION_STATE to a private storage path. Local-only use is recommended. Do not expose this research prototype on the public internet.

## Datasets

Read source terms before use. These links point to commonly used research datasets; current licenses, data access and exact layouts have not been checked here. Kaggle may require an account or acceptance of the competition terms.

| Modality | Dataset source | Required location / labels |
|---|---|---|
| MRI | https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset | data/raw/brain_mri/{Training,Testing}/{glioma,meningioma,pituitary,notumor}/ |
| Chest X-ray | https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia | data/raw/chest_xray/.../{train,val,test}/{NORMAL,PNEUMONIA}/ |
| Retina | https://www.kaggle.com/competitions/aptos2019-blindness-detection/data | data/raw/retina/train.csv and training images anywhere below it; only labeled training set |
| Dermoscopy | https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 | data/raw/dermoscopy/HAM10000_metadata.csv and image files anywhere below it |

For the MRI and X-ray datasets the parser recursively discovers class folders. For retina and dermoscopy, move the metadata CSV to the top-level modality folder. Verify labels and identifiers against the original source. No identifiers are inferred from medical content. Exact pixel duplicates are removed; near-duplicate scans and missing patient IDs need a manual audit. HAM10000 groups by lesion_id; pneumonia attempts to group person-prefixed filenames. Source-provided test folders are reserved. When reliable patient groups are unavailable, explicitly report that limitation and avoid presenting the split as patient-independent.

Optional automatic download (install kaggle and configure your own credentials first, check license):

```bash
python -m pip install kaggle
python scripts/download_datasets.py brain_mri
```


## Train a first model

Use a GPU if available. For GPU install, choose the compatible PyTorch and torchvision distributions for your CUDA/runtime from https://pytorch.org/get-started/locally/; then install the other dependencies. CPU works for small smoke tests but full training is likely slow.

```bash
python -m pip install -r requirements-ml.txt
python -m ml.data brain_mri data/raw/brain_mri
python -m ml.train --modalities brain_mri --epochs 20 --batch 16
```

Each training run creates matching model state and metadata:
```
checkpoints/medfusion-full-brain_mri.pth
checkpoints/medfusion-full-brain_mri.json
```
Metadata contains class order, architecture, calibration temperature, abstention threshold, training curve, held-out test metrics, seed and manifest checksum. Only load checkpoints you produced or trust. Run inference by placing the matching pair under checkpoints/ and restarting the API.

To prepare and train across all four modalities:

```bash
python -m ml.data chest_xray data/raw/chest_xray
python -m ml.data retina data/raw/retina
python -m ml.data dermoscopy data/raw/dermoscopy
python -m ml.train --modalities brain_mri chest_xray retina dermoscopy --epochs 30
```


The single shared model is saved to per-modality checkpoint pairs, calibrated independently per task. Train on identical manifests for all comparison runs. Keep the test split untouched while selecting architectures/hyperparameters. The included Colab notebook shows the basic workflow. You must arrange dataset and GPU access yourself.

### Baselines and ablation studies

```bash
python -m ml.train --modalities brain_mri --model resnet50 --pretrained --output experiments/resnet50
python -m scripts.run_experiments brain_mri --epochs 20
```

The experiment runner saves independent outputs under experiments/. Compare macro F1, sensitivity, specificity, ECE, ROC-AUC (where computable), class-level F1, Brier score and confusion matrices. For research publication, repeat across seeds with confidence intervals and perform external validation, subgroup analysis and a prospective expert review. Do not select the best result on held-out test data. The runner does not automatically create a publication-ready comparison chart.

## Specialist review

Register a dedicated specialist account locally. From the project directory, an administrator can assign the role using:

```bash
python -m backend.manage specialist@example.org --role specialist
```

Sign out and sign in again. Authorized specialists can view the review queue, view stored medical research images, and record agreement/disagreement or uncertainty. Users can view and delete their own analysis records and download reports.

## Docker and PostgreSQL (optional)

Copy .env.example to .env and set POSTGRES_PASSWORD to a URL-safe random value and MEDFUSION_SECRET to a long random value (never commit these). Then:

```bash
docker compose up --build
```

Database volumes and local analysis-image storage are persistent. Docker has not been run in the supplied build environment. For actual deployment, more security work is required: TLS, secret management, password reset and rate limiting, retention jobs, migrations, independent penetration testing, and health-data governance. Do not use real patient images or deploy clinically.

## Tests


```bash
python -m unittest discover -s tests -v
node --check dist/app.js
```

The tests use generated non-medical image fixtures exclusively to exercise validation and duplicate detection. Fixtures are not training samples. The local application refuses to serve a prediction without an evaluated checkpoint. Unit tests verify account flow, unauthorized access, specialist role protection and missing-model behavior. The PyTorch shape test runs only when torch is installed.

## Architecture and scope

See docs/ARCHITECTURE.md and docs/BUILD_STATUS.md. The dashboard is framework-free HTML/CSS/JavaScript so the identical interface can run in the private hosted preview and the local Python server without requiring a Node build. The requested React/Vite and SQLAlchemy/Alembic stack was intentionally simplified for the first runnable research build. PostgreSQL is supported through psycopg; SQLite avoids mandatory database setup.

**Medical safety:** The application cannot determine whether an image is a valid modality merely from its dimensions or image variance. Users manually confirm modality. Validated modality and out-of-distribution detection, robust external validation, calibration across hospitals and thorough clinical evaluation remain necessary. Do not use this application for diagnosis, triage or treatment.
