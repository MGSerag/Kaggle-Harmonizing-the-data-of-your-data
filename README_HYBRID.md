# Hybrid SDRF Pipeline

This README documents the scorer-aware hybrid SDRF extraction pipeline in this repo:

- deterministic lookup and normalization
- two-stage Gemini extraction
- internal training-set evaluation
- final test-set submission generation

The main entry points are:

- `build_lookup_corpus.py`
- `evaluate_train.py`
- `gemini_extract.py`
- `prompt_template.py`

## Overview
The pipeline is designed around the competition metric behavior, not just plain text extraction.

High-level flow:

1. Build a lookup corpus from the training SDRFs.
2. Parse publication text and raw file names.
3. Run Stage 1 Gemini to extract grounded paper-level evidence.
4. Run Stage 2 Gemini to assign canonical SDRF-ready values per raw file.
5. Post-process with deterministic snapping and fallback rules.
6. Evaluate internally on the training set or generate a test submission.

## How The Pipeline Works
The current pipeline mixes deterministic logic with LLM reasoning.

### 1. Lookup corpus
`build_lookup_corpus.py` reads `data/TrainingSDRFs` and creates reusable lookup artifacts in `artifacts/lookup`.

These artifacts include:

- per-column vocabularies
- per-column modes
- per-PXD gold values
- filename pattern priors
- ontology alias dictionaries
- optional PRIDE / ProteomeXchange cache

This helps the pipeline normalize outputs into forms that are closer to training gold values.

### 2. Stage 1: evidence miner
Stage 1 reads the paper text and extracts only grounded metadata evidence.

It returns:

- `paper_facts`
- `raw_file_hints`
- `column_state`

This stage is meant to answer:

- what is actually supported by the paper
- which fields are unknown
- which fields are not applicable

### 3. Stage 2: row builder
Stage 2 takes:

- stage-1 evidence
- lookup candidates
- rule-based candidates
- raw file names
- filename token hints

It produces the final per-row SDRF payload for each raw file.

This stage is meant to answer:

- which value should go in which SDRF column
- which values are shared across all files in a PXD
- which values differ by row

### 4. Deterministic post-processing
After Gemini:

- values are normalized
- candidate values are snapped toward training vocabulary when close enough
- row-level filename hints are applied
- fallback placeholders are assigned

This is important because the leaderboard metric is sensitive to extra near-duplicate values.

## Model Defaults
The default model for both stages is:

- `gemini-3.1-flash-lite-preview`

You can override either stage:

```powershell
python gemini_extract.py --stage1-model gemini-3.1-flash-lite-preview --stage2-model gemini-3.1-flash-lite-preview
```

## Before You Run
Activate your environment and make sure `.env` contains a valid Gemini key.

Example `.env`:

```env
GEMINI_API_KEY=your_real_key_here
```

## Commands
### 1. Build the lookup corpus
Run this first.

```powershell
python build_lookup_corpus.py --training-sdrf-dir data/TrainingSDRFs --sample-submission data/SampleSubmission.csv --output-dir artifacts/lookup
```

If you also want to prefill remote metadata:

```powershell
python build_lookup_corpus.py --training-sdrf-dir data/TrainingSDRFs --sample-submission data/SampleSubmission.csv --output-dir artifacts/lookup --prefill-remote
```

### 2. Internal scoring on the training set
This runs extraction on the training publications and scores the predictions against mapped training SDRFs.

Lookup-heavy baseline without Gemini:

```powershell
python evaluate_train.py --training-sdrf-dir data/TrainingSDRFs --training-pubtext-dir data/TrainingPubText --sample-submission data/SampleSubmission.csv --lookup-dir artifacts/lookup --mode lookup --prediction-output data/train_predictions.csv --metrics-output data/train_eval_metrics.csv --solution-output data/train_solution.csv
```

Hybrid run with Gemini enabled:

```powershell
python evaluate_train.py --training-sdrf-dir data/TrainingSDRFs --training-pubtext-dir data/TrainingPubText --sample-submission data/SampleSubmission.csv --lookup-dir artifacts/lookup --mode hybrid --prediction-output data/train_predictions_hybrid.csv --metrics-output data/train_eval_metrics_hybrid.csv --solution-output data/train_solution.csv
```

If extraction already finished and you only want the scoring phase:

```powershell
python evaluate_train.py --training-sdrf-dir data/TrainingSDRFs --training-pubtext-dir data/TrainingPubText --sample-submission data/SampleSubmission.csv --lookup-dir artifacts/lookup --mode lookup --prediction-csv data/train_predictions.csv --solution-output data/train_solution.csv --metrics-output data/train_eval_metrics.csv
```

### 3. Run on the test set and create a submission
This reads `data/SampleSubmission.csv`, loads pub text from `data/TestPubText`, and writes a new submission CSV.

```powershell
python gemini_extract.py --sample-submission data/SampleSubmission.csv --lookup-dir artifacts/lookup --output data/gemini_submission_v2.csv
```

You can limit the run while debugging:

```powershell
python gemini_extract.py --sample-submission data/SampleSubmission.csv --lookup-dir artifacts/lookup --output data/debug_submission.csv --max-pxds 3
```

## Prompt Tuning
Prompts live in:

- `prompt_template.py`

There are two prompt renderers:

- `render_stage1_prompt(...)`
- `render_stage2_prompt(...)`

### Stage 1 tuning goals
Stage 1 should be tuned for evidence quality.

Good changes:

- make it stricter about only returning evidence-backed values
- ask it to omit unsupported candidates instead of guessing
- reduce verbosity in returned values
- emphasize canonical short strings over explanations

Bad changes:

- asking for free-form summaries
- allowing speculative guesses
- allowing row-level variation unless the evidence clearly supports it

### Stage 2 tuning goals
Stage 2 should be tuned for schema assignment quality.

Good changes:

- reinforce one canonical value per `PXD` and column unless row variation is required
- reinforce exact raw file keys and exact SDRF column names
- reinforce `Not Applicable` vs `not available`
- reinforce that output must be compact and canonical

Bad changes:

- asking for detailed explanations
- allowing synonyms for the same concept in different rows
- letting the model invent values not present in stage 1 or the lookup hints

### Recommended prompt tuning workflow
Use this loop:

1. Edit `prompt_template.py`.
2. Run a small debug extraction with `--max-pxds 1` or `--max-pxds 3`.
3. Run internal scoring on training data.
4. Inspect low-scoring columns and repeated unique-value explosions.
5. Only then run a full test submission.

### What to focus on first
If you are tuning prompts, focus on these behaviors first:

- canonical value formatting
- avoiding duplicate synonyms
- correct placeholder choice
- row-level variation only when clearly justified

## Troubleshooting
### Training evaluation looks stuck after `103/103`
That usually means extraction finished and the script is now in the scoring phase.

The current scoring step:

- loads `train_solution.csv`
- loads `train_predictions.csv`
- groups by `PXD`
- clusters unique values by similarity
- computes per-column metrics

That phase currently has little progress logging, so it can look idle even while still working.

If `data/train_predictions.csv` and `data/train_solution.csv` already exist, you can stop the terminal and rerun only the scoring step using `--prediction-csv`.

### Gemini request fails with `API key not valid`
That means the extraction run is making a real live Gemini call and the current shell session is using an invalid key.

Check:

- `.env` contains a valid `GEMINI_API_KEY`
- you are running the command from the repo root
- the same shell session sees that `.env`

### Training run worked but test extraction fails
This often happens when training evaluation was run in `lookup` mode.

`lookup` mode does not call Gemini, so it can succeed even if your Gemini key is invalid.

## Useful Files
- `build_lookup_corpus.py`: builds local lookup artifacts
- `evaluate_train.py`: evaluates on training SDRFs
- `gemini_extract.py`: generates a test submission
- `prompt_template.py`: stage 1 and stage 2 prompts
- `src/sdrf_hybrid/metric.py`: internal scorer-aware evaluation
- `src/sdrf_hybrid/pipeline.py`: main pipeline orchestration
