from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sdrf_hybrid.corpus_builder import build_lookup_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the scorer-aware lookup corpus from training SDRFs.")
    parser.add_argument(
        "--training-sdrf-dir",
        default="data/TrainingSDRFs",
        help="Directory containing cleaned SDRF TSV files.",
    )
    parser.add_argument(
        "--sample-submission",
        default="data/SampleSubmission.csv",
        help="Sample submission CSV used as the target schema.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/lookup",
        help="Directory where lookup artifacts will be written.",
    )
    parser.add_argument(
        "--prefill-remote",
        action="store_true",
        help="Fetch and cache PRIDE / ProteomeXchange project metadata for training PXDs.",
    )
    args = parser.parse_args()

    corpus = build_lookup_corpus(
        training_sdrf_dir=args.training_sdrf_dir,
        sample_submission_path=args.sample_submission,
        output_dir=args.output_dir,
        prefill_remote=args.prefill_remote,
    )
    print(f"Lookup corpus written to {args.output_dir}")
    print(f"Vocabulary columns: {len(corpus['column_vocab'])}")
    print(f"Training PXDs cached: {len(corpus['per_pxd_gold'])}")


if __name__ == "__main__":
    main()
