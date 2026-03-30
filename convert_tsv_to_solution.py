from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sdrf_hybrid.tsv_mapping import convert_training_sdrfs_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert training SDRF TSVs into submission-schema CSV.")
    parser.add_argument("--training-sdrf-dir", default="data/TrainingSDRFs")
    parser.add_argument("--sample-submission", default="data/SampleSubmission.csv")
    parser.add_argument("--output", default="data/solution.csv")
    args = parser.parse_args()

    solution_df = convert_training_sdrfs_dir(
        training_sdrf_dir=args.training_sdrf_dir,
        sample_submission_path=args.sample_submission,
        output_path=args.output,
    )
    print(f"Created {args.output} with {len(solution_df)} rows.")


if __name__ == "__main__":
    main()
