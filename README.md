# AI Character Celebrity Similarity Risk Scanner

This repository contains a local MVP for pre-publication similarity risk screening between AI anime/3D character images and a local celebrity reference gallery.

**This tool is for internal similarity risk screening only and does not constitute a legal conclusion.**

## System Boundaries

- Outputs only `Low`, `Medium`, or `High Similarity Risk`.
- Does not output or imply `infringement` / `non-infringement`.
- Processes images locally by default. It does not upload images to cloud services or call external APIs.
- First-run model initialization may download InsightFace or CLIP model weights from their public model hubs if they are not already cached locally.
- MVP scores are engineering signals for triage, not legal standards.

## Install

Python 3.10 or 3.11 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If `faiss-cpu` fails to install on Windows via pip, use conda:

```powershell
conda create -n similarity-risk python=3.10
conda activate similarity-risk
conda install -c conda-forge faiss-cpu
pip install -r requirements.txt
```

If `insightface` or `onnxruntime` installation fails, install Visual C++ build tools and retry. CPU mode is the default.

The first `build_index` run may download the InsightFace `buffalo_l` model from GitHub if it is not cached yet. The usual Windows cache path is:

```text
C:\Users\{username}\.insightface\models\buffalo_l
```

Later runs reuse the local cached model.

## Data Preparation

Place celebrity reference images under:

```text
data/sample_subset/stars/{celebrity_name}/*.jpg
data/sample_subset/stars/{celebrity_name}/*.png
```

Example:

```text
data/sample_subset/stars/example_star/reference_01.jpg
data/sample_subset/stars/example_star/reference_02.png
```

Do not add unauthorized or scraped celebrity images to a commercial production library without business and legal approval.

For a quick local dataset check:

```powershell
python scripts/check_star_dataset.py --stars-dir data/sample_subset/stars
```

This writes `artifacts/embeddings/star_dataset_check.csv`. The folder name `yangmi` works normally. If you later want more uniform romanization, `yang_mi` is optional; renaming is not required.

## 快速准备 MVP 明星测试图库

`scripts/collect_wikimedia_images.py` can semi-automatically collect MVP test images from Wikimedia Commons / Wikidata / Wikipedia public APIs. It is only for MVP technical validation and does not represent formal commercial authorization.

Default local celebrity directories:

```text
data/sample_subset/stars/fan_bingbing/
data/sample_subset/stars/hou_minghao/
data/sample_subset/stars/song_weilong/
data/sample_subset/stars/yangmi/
data/sample_subset/stars/zhang_linghe/
data/sample_subset/stars/zhao_liying/
```

Recommended run:

```powershell
python scripts/collect_wikimedia_images.py --names data/celebrity_names.csv --max-images 5 --max-candidates 12 --delay 2.0
```

The script uses `normalized_name` from `data/celebrity_names.csv` as the output folder. For example, `Yang Mi` is saved to `data/sample_subset/stars/yangmi/`, not `yang_mi`.

It writes source metadata to:

```text
data/sample_subset/stars/_download_manifest.csv
```

After downloading, manual review is required. Delete:

- group photos
- wrong-person images
- low-resolution images
- non-frontal or unsuitable face images
- severely occluded images
- poster images
- non-person images

Compliance reminder:

- These images are for MVP technical validation only.
- They do not represent formal commercial authorization.
- A production/company workflow must maintain an authorization register and data source review.

Then run:

```powershell
python scripts/check_star_dataset.py --stars-dir data/sample_subset/stars
python scripts/build_index.py --config configs/dev.yaml
```

## Build Index

```powershell
python scripts/build_index.py --config configs/dev.yaml
```

The command builds:

- `artifacts/embeddings/star_manifest.csv`
- `artifacts/indexes/face.index`
- `artifacts/indexes/clip.index` when CLIP is enabled and available
- `artifacts/indexes/clip_face.index` when CLIP and face crops are available
- `artifacts/indexes/*_metadata.csv`
- `artifacts/indexes/failed_images.csv`

For cross-domain anime/AI character testing, the MVP uses three retrieval branches:

- `face_score`: InsightFace face embedding score.
- `clip_score`: full-image CLIP visual/style score.
- `clip_face_score`: CLIP score on detected/aligned face crops.

The final score is fused by `style_bucket`:

- `real_photo`
- `semi_real_ai`
- `anime_3d`
- `anime_2d`

These scores are model similarity signals, not percentages or legal conclusions.

To batch-evaluate anime/AI query images:

```powershell
python scripts/evaluate_anime_queries.py --config configs/dev.yaml --anime-dir data/sample_subset/anime --top-k 5 --style-bucket anime_3d
```

The output is:

```text
artifacts/reports/anime_query_results.csv
```

## Run Gradio Demo

```powershell
python scripts/run_gradio.py --config configs/dev.yaml
```

Open the printed local URL, usually:

```text
http://127.0.0.1:7860
```

## Output Explanation

- `face_score`: face/identity-oriented visual similarity from InsightFace embeddings.
- `clip_score`: whole-image visual/style auxiliary similarity from CLIP. CLIP is not an identity judgment model.
- `final_score`: weighted engineering fusion score.
- `Low / Medium / High`: internal similarity risk level for review routing.
- JSON reports include hashes, model/index/threshold versions, candidates, risk level, and the disclaimer.

## Thresholds

Default MVP thresholds:

- `Low`: `final_score < 0.35`
- `Medium`: `0.35 <= final_score < 0.55`
- `High`: `final_score >= 0.55`

These are initial engineering thresholds only. They are not legal standards. A production system should calibrate thresholds on an authorized, representative validation set with human review labels.

## Human Review Log

The Gradio demo saves review actions to:

```text
artifacts/reports/review_log.csv
```

Allowed actions:

- `Pass`
- `Needs Edit Review`
- `Needs Legal Review`
- `Block Redesign`

## FAQ

**Anime face detection failed. What should I do?**  
Anime/3D faces can fail in face detectors trained mainly on real faces. The MVP falls back to CLIP-only mode when CLIP is available. If both branches fail, the report records a clear failure reason.

**Can this run without a GPU?**  
Yes. The default configuration uses CPU execution for InsightFace and FAISS CPU.

**What happens if CLIP fails to load?**  
The system continues in face-only mode. CLIP is an optional whole-image/style auxiliary branch.

**Why are results inaccurate?**  
This MVP is designed to demonstrate workflow, evidence generation, and review logging. Production accuracy requires authorized data, cross-domain evaluation, threshold calibration, and likely additional modeling.

## Compliance Reminder

- Celebrity image sources and authorization must be confirmed by business/legal owners.
- Do not directly use unauthorized scraped images in a commercial production library.
- Original images, uploaded images, aligned face crops, embeddings, JSON reports, and review logs should all be treated as sensitive data.
- **This tool is for internal similarity risk screening only and does not constitute a legal conclusion.**
