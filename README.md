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
- `branch_hit_count`: number of retrieval branches where the candidate appears.
- `top1_top2_margin`: Top-1 final score minus Top-2 final score.

The final score is fused by `style_bucket`:

- `real_photo`
- `semi_real_ai`
- `anime_3d`
- `anime_2d`

These scores are model similarity signals, not percentages or legal conclusions.

Cross-domain Matching v0.2 adds `Unable to Assess` for cases where model confidence is insufficient, such as CLIP-only results or very small Top-1/Top-2 margins. `Unable to Assess` means the sample needs manual review; it is not a legal conclusion.

## v0.3-A Geometric Attribute Core

v0.3-A adds an independent geometric feature core for future `geo_attr_score` work. It is not connected to `build_index`, search, or Gradio yet. Geometric features are intended as auxiliary explanation signals only; `geo_attr_score` is not a legal conclusion and will not independently route a case to High.

To batch-evaluate anime/AI query images:

```powershell
python scripts/evaluate_anime_queries.py --config configs/dev.yaml --anime-dir data/sample_subset/anime --top-k 5 --style-bucket anime_3d
```

The output is:

```text
artifacts/reports/anime_query_results.csv
```

## 批量测试动漫/AI角色图

Place anime or AI character query images under:

```text
data/sample_subset/anime/
```

Supported formats are `.jpg`, `.jpeg`, `.png`, and `.webp`, case-insensitive. The evaluator scans this folder recursively and calls the existing `SimilaritySearcher`; it does not reimplement or train models.

Run:

```powershell
python scripts/evaluate_anime_queries.py --config configs/dev.yaml --anime-dir data/sample_subset/anime --top-k 5
```

The script writes one JSON evidence report per query image and a CSV summary:

```text
artifacts/reports/anime_query_results.csv
```

For manual baseline labeling, fill in:

```text
data/sample_subset/anime_labels.csv
```

Allowed `style_bucket` values:

- `real_photo`
- `semi_real_ai`
- `anime_3d`
- `anime_2d`

Allowed `human_similarity_level` values:

- `high`
- `medium`
- `low`
- `none`
- `unsure`

Current results are a cross-domain MVP baseline only and do not represent a legal conclusion.

## 准备公司真实样本 real_sample

Place company-provided real output samples under:

```text
data/sample_subset/anime/real_sample/
```

These files may have Chinese names, WeChat names, spaces, or special characters. Before evaluation, copy them to ASCII-safe filenames:

```powershell
.venv\Scripts\python.exe scripts\prepare_real_sample_dataset.py --input-dir data\sample_subset\anime\real_sample --output-dir data\sample_subset\anime\real_sample_safe
```

Then evaluate the safe directory:

```powershell
.venv\Scripts\python.exe scripts\evaluate_anime_queries.py --config configs\dev.yaml --anime-dir data\sample_subset\anime\real_sample_safe --top-k 5 --style-bucket semi_real_ai
```

Save the evaluation output if needed:

```powershell
Copy-Item artifacts\reports\anime_query_results.csv artifacts\reports\real_sample_v03_results.csv
```

Fill manual opinions in:

```text
data/sample_subset/anime_manual_opinions_real_sample.csv
```

Then generate structured labels:

```powershell
.venv\Scripts\python.exe scripts\fill_anime_labels_from_opinions.py --opinions data\sample_subset\anime_manual_opinions_real_sample.csv --labels data\sample_subset\anime_labels_real_sample.csv --overwrite
```

`real_sample/` and `real_sample_safe/` are company real samples and should not be committed to GitHub. System outputs are similarity risk screening signals only and do not constitute legal conclusions.

## 根据人工意见填充 anime_labels.csv

Use this helper when you have written manual opinions for anime/AI query images and want to turn them into structured evaluation labels.

Workflow:

1. Put anime/AI character images under `data/sample_subset/anime/`.
2. Run the system baseline:

```powershell
python scripts/evaluate_anime_queries.py --config configs/dev.yaml --anime-dir data/sample_subset/anime --top-k 5 --style-bucket anime_3d
```

3. Write human opinions in:

```text
data/sample_subset/anime_manual_opinions.csv
```

The file has two columns:

```text
query_image,user_opinion
```

Example:

```text
semi_real_ai_female/anime_001.jpg,我觉得有点像杨幂，主要是眉眼和脸型有相似，但不是特别明显，建议人工复核
```

4. Fill or update structured labels:

```powershell
python scripts/fill_anime_labels_from_opinions.py --opinions data/sample_subset/anime_manual_opinions.csv --labels data/sample_subset/anime_labels.csv
```

By default, existing non-empty labels are not overwritten. To replace them:

```powershell
python scripts/fill_anime_labels_from_opinions.py --opinions data/sample_subset/anime_manual_opinions.csv --labels data/sample_subset/anime_labels.csv --overwrite
```

The script writes:

```text
data/sample_subset/anime_labels.csv
artifacts/reports/anime_label_fill_log.csv
```

Then compare `data/sample_subset/anime_labels.csv` with `artifacts/reports/anime_query_results.csv` to evaluate whether the system is trustworthy enough for your internal screening workflow.

Important: `anime_labels.csv` is a human-label file. It is not a system prediction and should not be copied from system output.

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
