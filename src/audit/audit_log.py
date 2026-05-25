from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.schemas import ReviewAction


def append_review_log(review_action: ReviewAction, output_csv: str | Path) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(review_action, "model_dump"):
        row = review_action.model_dump()
    else:
        row = review_action.dict()

    columns = [
        "report_id",
        "created_at",
        "reviewer_action",
        "reviewer_note",
        "final_score",
        "risk_level",
        "top1_candidate",
    ]
    df = pd.DataFrame([row], columns=columns)
    df.to_csv(output_path, mode="a", header=not output_path.exists(), index=False)

