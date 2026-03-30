from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


ID_COLUMNS = ("ID", "PXD", "Raw Data File", "Usage")

ROW_LEVEL_COLUMNS = {
    "Characteristics[BiologicalReplicate]",
    "Characteristics[Label]",
    "Comment[FractionIdentifier]",
    "FactorValue[FractionIdentifier]",
}

UNKNOWN_RELEVANT_COLUMNS = {
    "Characteristics[Age]",
    "Characteristics[AlkylationReagent]",
    "Characteristics[AncestryCategory]",
    "Characteristics[BiologicalReplicate]",
    "Characteristics[CellLine]",
    "Characteristics[CellPart]",
    "Characteristics[CellType]",
    "Characteristics[CleavageAgent]",
    "Characteristics[DevelopmentalStage]",
    "Characteristics[Disease]",
    "Characteristics[Label]",
    "Characteristics[MaterialType]",
    "Characteristics[Modification]",
    "Characteristics[Organism]",
    "Characteristics[OrganismPart]",
    "Characteristics[ReductionReagent]",
    "Characteristics[SamplingTime]",
    "Characteristics[Sex]",
    "Comment[AcquisitionMethod]",
    "Comment[FractionIdentifier]",
    "Comment[FragmentationMethod]",
    "Comment[Instrument]",
    "Comment[PrecursorMassTolerance]",
    "Comment[FragmentMassTolerance]",
    "Comment[Separation]",
    "FactorValue[Disease]",
}

NEVER_GLOBAL_COLUMNS = {
    "Characteristics[Age]",
    "Characteristics[AnatomicSiteTumor]",
    "Characteristics[AncestryCategory]",
    "Characteristics[BMI]",
    "Characteristics[Bait]",
    "Characteristics[CellLine]",
    "Characteristics[CellPart]",
    "Characteristics[Compound]",
    "Characteristics[Depletion]",
    "Characteristics[DevelopmentalStage]",
    "Characteristics[DiseaseTreatment]",
    "Characteristics[GeneticModification]",
    "Characteristics[Genotype]",
    "Characteristics[GrowthRate]",
    "Characteristics[NumberOfBiologicalReplicates]",
    "Characteristics[NumberOfSamples]",
    "Characteristics[NumberOfTechnicalReplicates]",
    "Characteristics[OriginSiteDisease]",
    "Characteristics[PooledSample]",
    "Characteristics[SamplingTime]",
    "Characteristics[Sex]",
    "Characteristics[SpikedCompound]",
    "Characteristics[Staining]",
    "Characteristics[Strain]",
    "Characteristics[SyntheticPeptide]",
    "Characteristics[Temperature]",
    "Characteristics[Time]",
    "Characteristics[Treatment]",
    "Characteristics[TumorCellularity]",
    "Characteristics[TumorGrade]",
    "Characteristics[TumorSite]",
    "Characteristics[TumorSize]",
    "Characteristics[TumorStage]",
    "Comment[CollisionEnergy]",
    "Comment[NumberOfFractions]",
    "FactorValue[Bait]",
    "FactorValue[CellPart]",
    "FactorValue[Compound]",
    "FactorValue[ConcentrationOfCompound].1",
    "FactorValue[Disease]",
    "FactorValue[FractionIdentifier]",
    "FactorValue[GeneticModification]",
    "FactorValue[Temperature]",
    "FactorValue[Treatment]",
}


@dataclass(frozen=True)
class SubmissionSchema:
    all_columns: list[str]
    target_columns: list[str]


def base_column_name(column_name: str) -> str:
    if "." not in column_name:
        return column_name
    stem, suffix = column_name.rsplit(".", 1)
    return stem if suffix.isdigit() else column_name


def load_submission_schema(sample_submission_path: str | Path) -> SubmissionSchema:
    template_df = pd.read_csv(sample_submission_path, nrows=0)
    all_columns = list(template_df.columns)
    target_columns = [column for column in all_columns if column not in ID_COLUMNS]
    return SubmissionSchema(all_columns=all_columns, target_columns=target_columns)


def blank_prediction_frame(template_df: pd.DataFrame, target_columns: Iterable[str]) -> pd.DataFrame:
    prediction_df = template_df.copy()
    for column in target_columns:
        prediction_df[column] = "Not Applicable"
    return prediction_df


def default_placeholder(column_name: str, meaningful_but_unknown: bool = False) -> str:
    if meaningful_but_unknown or column_name in UNKNOWN_RELEVANT_COLUMNS:
        return "not available"
    return "Not Applicable"


def is_row_level_column(column_name: str) -> bool:
    return column_name in ROW_LEVEL_COLUMNS


def should_allow_global_fallback(column_name: str) -> bool:
    return column_name not in NEVER_GLOBAL_COLUMNS
