# Product Vision

Risk-Scanner is an internal pre-publication similarity risk screening prototype for AI animation and anime character teams. It helps identify visual similarity risk between AI anime, semi-realistic, or stylized character images and real celebrities before release.

The product provides Top-K celebrity candidates, calibrated risk levels, evidence reports, and a human review feedback loop. It is designed for candidate generation, risk triage, and review evidence, not for automatic legal judgment.

## Non-goals

- Do not automatically determine infringement.
- Do not output legal conclusions.
- Do not replace legal or compliance review.
- Do not serve as a public celebrity search product.
- Do not treat any single score as the final conclusion.

## Target Users

- Designers
- Content reviewers
- Legal and compliance reviewers
- Administrators

## Core Workflow

Upload character image
-> select style bucket
-> system scan
-> return Top-K celebrity candidates
-> output Low / Medium / High / Unable to Assess
-> display face_score / clip_face_score / clip_full_score / geo_attr_score
-> generate evidence report
-> human review
-> review result feedback loop

## Algorithm Signals and Product Meaning

- `face_score`: Face-identity-oriented similarity from the face embedding branch. It is strongest for real-photo to real-photo comparison and may be less reliable for anime or heavily stylized characters.
- `clip_face_score`: CLIP similarity computed on detected face crops. It is a key cross-domain signal because it focuses CLIP on facial appearance instead of the full scene.
- `clip_full_score`: Full-image CLIP similarity. It can capture overall styling, hair, makeup, clothing, pose, and composition, but it can also create style-driven false positives.
- `geo_attr_score`: Experimental geometric similarity based on normalized facial proportions. It is only used as an auxiliary review signal and does not independently determine risk level.
- `branch_hit_count`: Number of core retrieval branches where the same candidate appears. Multi-branch agreement is more meaningful than a single weak signal.
- `top1_top2_margin`: Difference between the Top-1 and Top-2 candidate scores. A small margin indicates ambiguity and lower confidence.
- `Unable to Assess`: A reliable product state for image quality issues, detection failure, branch conflict, CLIP-only evidence, or insufficient evidence. It means the system should not force a Low / Medium / High decision.

## Risk Level Definition

Low:
No obvious visual similarity risk.

Medium:
Some visual similarity or multiple weak branch signals exist. Editorial or content review is recommended.

High:
Multiple evidence signals agree or one strong similarity signal exists. Focused review and legal or compliance attention are recommended.

Unable to Assess:
Image quality, detection failure, branch conflict, or insufficient evidence prevents reliable system assessment. Manual handling is required.

## Current Technical Status

The current prototype includes:

- `face_score`
- `clip_face_score`
- `clip_full_score`
- `branch_hit_count`
- `candidate_margin` / `top1_top2_margin`
- `Unable to Assess`
- `geo_attr_score` in progress
- JSON evidence report
- Batch evaluation
- Label tooling

## Future Product Roadmap

Phase 1 Algorithm MVP:
Validate local retrieval, score fusion, risk routing, evidence reports, and manual labels.

Phase 2 Product-oriented Cross-domain PoC:
Strengthen cross-domain anime / semi-real / real matching, improve evaluation, and calibrate thresholds with human review labels.

Phase 3 Internal Product Prototype with FastAPI:
Add a backend API, persistent reports, review workflows, and internal integration points while keeping model execution controlled and auditable.

Phase 4 Company Internal Beta:
Add login, company IP whitelist, database storage, object storage, audit logs, retention controls, and operational monitoring.

## Deployment Principle

Future deployment may run on a Hong Kong server or inside a company intranet. Any deployment must include:

- HTTPS
- Login
- Company IP whitelist
- Audit log
- Data retention policy

This tool is for internal similarity risk screening only and does not constitute a legal conclusion.
