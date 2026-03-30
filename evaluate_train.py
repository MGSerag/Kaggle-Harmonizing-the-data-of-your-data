from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sdrf_hybrid.gemini_client import GeminiJSONClient, GeminiModelConfig
from sdrf_hybrid.metric import score_frames
from sdrf_hybrid.pipeline import PipelineConfig, run_pipeline
from sdrf_hybrid.schema import blank_prediction_frame, load_submission_schema
from sdrf_hybrid.tsv_mapping import convert_training_sdrfs_dir


def _build_training_template(solution_df: pd.DataFrame, sample_submission_path: str) -> pd.DataFrame:
    schema = load_submission_schema(sample_submission_path)
    template_df = solution_df[schema.all_columns].copy()
    return blank_prediction_frame(template_df, schema.target_columns)


def _mode_to_flags(mode: str) -> dict[str, bool]:
    if mode == "hybrid":
        return {
            "use_stage1_llm": True,
            "use_stage2_llm": True,
            "use_rules": True,
            "use_global_fallbacks": True,
        }
    if mode == "lookup":
        return {
            "use_stage1_llm": False,
            "use_stage2_llm": False,
            "use_rules": True,
            "use_global_fallbacks": True,
        }
    if mode == "rules":
        return {
            "use_stage1_llm": False,
            "use_stage2_llm": False,
            "use_rules": True,
            "use_global_fallbacks": False,
        }
    if mode == "llm_only":
        return {
            "use_stage1_llm": True,
            "use_stage2_llm": True,
            "use_rules": False,
            "use_global_fallbacks": False,
        }
    raise ValueError(f"Unsupported mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the hybrid pipeline on training SDRFs.")
    parser.add_argument("--training-sdrf-dir", default="data/TrainingSDRFs")
    parser.add_argument("--training-pubtext-dir", default="data/TrainingPubText")
    parser.add_argument("--sample-submission", default="data/SampleSubmission.csv")
    parser.add_argument("--lookup-dir", default="artifacts/lookup")
    parser.add_argument("--prediction-csv", default=None)
    parser.add_argument("--prediction-output", default="data/train_predictions.csv")
    parser.add_argument("--metrics-output", default="data/train_eval_metrics.csv")
    parser.add_argument("--solution-output", default="data/train_solution.csv")
    parser.add_argument("--mode", choices=["hybrid", "lookup", "rules", "llm_only"], default="lookup")
    parser.add_argument("--stage1-model", default="gemini-3.1-flash-lite-preview")
    parser.add_argument("--stage2-model", default="gemini-3.1-flash-lite-preview")
    parser.add_argument("--max-pxds", type=int, default=None)
    parser.add_argument("--usage-report-json", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    solution_df = convert_training_sdrfs_dir(
        training_sdrf_dir=args.training_sdrf_dir,
        sample_submission_path=args.sample_submission,
        output_path=args.solution_output,
    )

    if args.prediction_csv:
        prediction_df = pd.read_csv(args.prediction_csv)
    else:
        template_df = _build_training_template(solution_df, args.sample_submission)
        mode_flags = _mode_to_flags(args.mode)
        config = PipelineConfig(
            sample_submission_path=args.sample_submission,
            lookup_dir=args.lookup_dir,
            pubtext_dirs=(args.training_pubtext_dir,),
            model_config=GeminiModelConfig(
                stage1_model=args.stage1_model,
                stage2_model=args.stage2_model,
            ),
            max_pxds=args.max_pxds,
            **mode_flags,
        )
        llm_required = mode_flags["use_stage1_llm"] or mode_flags["use_stage2_llm"]
        client = GeminiJSONClient() if llm_required else None
        prediction_df = run_pipeline(template_df=template_df, config=config, client=client)
        prediction_df.to_csv(args.prediction_output, index=False)
        if client is not None:
            print(client.format_usage_report())
            if args.usage_report_json:
                import json

                with open(args.usage_report_json, "w", encoding="utf-8") as handle:
                    json.dump(client.get_usage_report(), handle, indent=2)
                print(f"Saved usage report to {args.usage_report_json}")

    result = score_frames(solution_df=solution_df, submission_df=prediction_df, row_id_column_name="ID")
    result.detailed_metrics.to_csv(args.metrics_output, index=False)
    print(f"Internal train score: {result.score:.6f}")
    print(f"Detailed metrics saved to {args.metrics_output}")


if __name__ == "__main__":
    main()
