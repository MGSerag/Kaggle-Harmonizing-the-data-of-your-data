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
from sdrf_hybrid.pipeline import PipelineConfig, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the scorer-aware hybrid Gemini SDRF extractor.")
    parser.add_argument("--sample-submission", default="data/SampleSubmission.csv")
    parser.add_argument("--output", default="data/gemini_submission.csv")
    parser.add_argument("--lookup-dir", default="artifacts/lookup")
    parser.add_argument(
        "--pubtext-dir",
        action="append",
        dest="pubtext_dirs",
        default=["data/TestPubText", "data/TrainingPubText"],
        help="PubText directories to search, in priority order. Repeat to add multiple.",
    )
    parser.add_argument("--max-pxds", type=int, default=None)
    parser.add_argument("--stage1-model", default="gemini-3.1-flash-lite-preview")
    parser.add_argument("--stage2-model", default="gemini-3.1-flash-lite-preview")
    parser.add_argument("--disable-stage1", action="store_true")
    parser.add_argument("--disable-stage2", action="store_true")
    parser.add_argument("--disable-rules", action="store_true")
    parser.add_argument("--disable-global-fallbacks", action="store_true")
    parser.add_argument("--usage-report-json", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    template_df = pd.read_csv(args.sample_submission)
    config = PipelineConfig(
        sample_submission_path=args.sample_submission,
        lookup_dir=args.lookup_dir,
        pubtext_dirs=tuple(args.pubtext_dirs),
        model_config=GeminiModelConfig(
            stage1_model=args.stage1_model,
            stage2_model=args.stage2_model,
        ),
        use_stage1_llm=not args.disable_stage1,
        use_stage2_llm=not args.disable_stage2,
        use_rules=not args.disable_rules,
        use_global_fallbacks=not args.disable_global_fallbacks,
        max_pxds=args.max_pxds,
    )
    llm_required = not args.disable_stage1 or not args.disable_stage2
    client = GeminiJSONClient() if llm_required else None
    prediction_df = run_pipeline(template_df=template_df, config=config, client=client)
    prediction_df.to_csv(args.output, index=False)
    print(f"Saved submission to {args.output}")
    if client is not None:
        print(client.format_usage_report())
        if args.usage_report_json:
            import json

            with open(args.usage_report_json, "w", encoding="utf-8") as handle:
                json.dump(client.get_usage_report(), handle, indent=2)
            print(f"Saved usage report to {args.usage_report_json}")


if __name__ == "__main__":
    main()
