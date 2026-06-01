from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audit.audit_log import append_review_log
from src.common.config import load_config
from src.common.hashing import sha256_file
from src.common.safe_paths import safe_copy_image
from src.common.schemas import ReviewAction
from src.evidence.build_evidence_pack import TOOL_WARNING, create_report, save_report
from src.fusion.risk_router import get_recommended_action
from src.retrieval.search_topk import SimilaritySearcher


CANDIDATE_TABLE_COLUMNS = [
    "celebrity_name",
    "face_score",
    "clip_score",
    "clip_face_score",
    "geo_attr_score",
    "geo_quality",
    "geo_branch_hit",
    "final_score",
    "risk_level",
    "branch_hit_count",
    "top1_top2_margin",
    "recommended_action",
]
GEO_HELP_TEXT = (
    "geo_attr_score is an experimental geometric similarity signal based on normalized facial proportions. "
    "It is shown for review assistance only and does not independently determine final_score, risk_level, "
    "or any legal conclusion."
)


def _candidate_rows(candidates):
    rows = []
    for candidate in candidates:
        rows.append(
            {
                "celebrity_name": candidate.celebrity_name,
                "face_score": candidate.face_score,
                "clip_score": candidate.clip_score,
                "clip_face_score": candidate.clip_face_score,
                "geo_attr_score": candidate.geo_attr_score,
                "geo_quality": candidate.geo_quality,
                "geo_branch_hit": candidate.geo_branch_hit,
                "final_score": candidate.final_score,
                "risk_level": candidate.risk_level,
                "branch_hit_count": candidate.branch_hit_count,
                "top1_top2_margin": candidate.top1_top2_margin,
                "recommended_action": get_recommended_action(candidate.risk_level),
            }
        )
    return pd.DataFrame(rows, columns=CANDIDATE_TABLE_COLUMNS)


def build_app(config_path: str):
    import gradio as gr

    config = load_config(config_path)
    searcher = SimilaritySearcher(config_path)
    uploads_dir = Path(config["paths"]["uploads_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    uploads_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    def run_scan(image_path: str | None, top_k: int, style_bucket: str):
        if not image_path:
            empty = pd.DataFrame(columns=CANDIDATE_TABLE_COLUMNS)
            return empty, "No image uploaded", "", None, None, None, "", None

        source = Path(image_path)
        try:
            uploaded_path, upload_metadata = safe_copy_image(
                source,
                uploads_dir,
                prefix=f"query_{sha256_file(source)[:12]}",
            )
        except ValueError as exc:
            empty = pd.DataFrame(columns=CANDIDATE_TABLE_COLUMNS)
            return empty, f"Unsupported image upload: {exc}", "", None, None, None, "", None

        candidates = searcher.search(uploaded_path, top_k_celebrities=int(top_k), style_bucket=style_bucket)
        report = create_report(
            uploaded_path,
            candidates,
            config,
            failure_reason=searcher.last_failure_reason if not candidates else None,
            style_bucket=style_bucket,
            upload_metadata=upload_metadata,
        )
        report_path = save_report(report, reports_dir)
        overall = report["risk_level"]
        if report.get("failure_reason"):
            overall = f"{overall} (scan incomplete: {report['failure_reason']})"
        top1_path = candidates[0].evidence_paths[0] if candidates and candidates[0].evidence_paths else ""
        top1_preview = top1_path if top1_path and Path(top1_path).exists() else None
        query_face_crop = searcher.last_query_face_crop_path if searcher.last_query_face_crop_path else None
        manual_review_message = ""
        if report["risk_level"] == "Unable to Assess":
            manual_review_message = "This sample requires manual review because the model confidence is insufficient."
        return _candidate_rows(candidates), overall, manual_review_message, report_path, report, query_face_crop, top1_path, top1_preview

    def save_review(report: dict | None, reviewer_action: str, reviewer_note: str):
        if not report:
            return "Run a scan before saving review."
        results = report.get("top_k_results", [])
        top1 = results[0] if results else {}
        review = ReviewAction(
            report_id=report["report_id"],
            reviewer_action=reviewer_action,
            reviewer_note=reviewer_note or "",
            final_score=float(top1.get("final_score", 0.0)),
            risk_level=report.get("risk_level", "Medium"),
            top1_candidate=top1.get("celebrity_name"),
        )
        append_review_log(review, reports_dir / "review_log.csv")
        return f"Saved review for {report['report_id']}."

    with gr.Blocks(title="AI Character Celebrity Similarity Risk Scanner") as demo:
        gr.Markdown("# AI Character Celebrity Similarity Risk Scanner")
        gr.Markdown(f"**{TOOL_WARNING}**")
        report_state = gr.State(value=None)

        with gr.Row():
            upload = gr.Image(label="Upload AI anime/3D character image", type="filepath")
            with gr.Column():
                top_k = gr.Slider(1, 10, value=int(config["retrieval"].get("top_k_celebrities", 5)), step=1, label="Top-K celebrities")
                style_bucket = gr.Dropdown(
                    ["real_photo", "semi_real_ai", "anime_3d", "anime_2d"],
                    value="anime_3d",
                    label="Style bucket",
                )
                run_button = gr.Button("Run Similarity Scan", variant="primary")

        gr.Markdown("Score is a model similarity signal, not a percentage or legal conclusion.")
        gr.Markdown(GEO_HELP_TEXT)
        results = gr.Dataframe(label="Top-K candidates", interactive=False)
        overall_risk = gr.Textbox(label="Overall risk level", interactive=False)
        manual_review_message = gr.Textbox(label="Manual review note", interactive=False)
        with gr.Row():
            query_face_crop = gr.Image(label="Detected query face crop", type="filepath")
            top1_reference_preview = gr.Image(label="Top-1 matched reference preview", type="filepath")
        top1_reference_path = gr.Textbox(label="Top-1 matched reference image path", interactive=False)
        report_file = gr.File(label="Download JSON report")

        gr.Markdown("## Human Review")
        reviewer_action = gr.Dropdown(
            ["Pass", "Needs Edit Review", "Needs Legal Review", "Block Redesign"],
            value="Needs Edit Review",
            label="Reviewer action",
        )
        reviewer_note = gr.Textbox(label="Reviewer note", lines=3)
        save_button = gr.Button("Save Review")
        save_status = gr.Textbox(label="Review save status", interactive=False)

        run_button.click(
            run_scan,
            inputs=[upload, top_k, style_bucket],
            outputs=[
                results,
                overall_risk,
                manual_review_message,
                report_file,
                report_state,
                query_face_crop,
                top1_reference_path,
                top1_reference_preview,
            ],
        )
        save_button.click(
            save_review,
            inputs=[report_state, reviewer_action, reviewer_note],
            outputs=[save_status],
        )

    return demo, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Gradio demo.")
    parser.add_argument("--config", default="configs/dev.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    demo, config = build_app(args.config)
    demo.launch(
        server_name=config["app"].get("gradio_host", "127.0.0.1"),
        server_port=int(config["app"].get("gradio_port", 7860)),
    )


if __name__ == "__main__":
    main()
