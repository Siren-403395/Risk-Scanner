# Architecture

The MVP runs locally and screens an uploaded AI anime/3D character image against a local celebrity reference gallery.

```text
upload image
  -> detect/align
  -> face embedding
  -> FAISS search
  -> score fusion
  -> risk routing
  -> JSON report
  -> human review
```

CLIP is optional:

```text
upload image
  -> whole-image CLIP embedding
  -> CLIP FAISS search
  -> auxiliary style/visual score
```

## Components

- `src/data`: manifest creation and local image validation.
- `src/inference`: InsightFace detection/alignment/embedding and optional CLIP extraction.
- `src/retrieval`: local FAISS index build and Top-K search.
- `src/fusion`: score fusion and risk routing.
- `src/evidence`: JSON evidence report generation.
- `src/audit`: human review CSV logging.
- `scripts`: local CLI entry points.

## Production Roadmap

- Improve CLIP/attribute auxiliary branches.
- Add cross-domain triplet/Siamese calibration for anime-to-real similarity.
- Move vector storage from FAISS files to Milvus only after MVP validation.
- Add MLflow/DVC for model/data/version tracking.
- Harden evidence chain, retention jobs, audit policy, and access control.

**This tool is for internal similarity risk screening only and does not constitute a legal conclusion.**

