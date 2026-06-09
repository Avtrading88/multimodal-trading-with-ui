from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset, ClassificationPreset


@dataclass
class EvidentlyConfig:
    output_dir: str = "outputs"
    report_name_prefix: str = "evidently"
    target_col: str = "Y_UP"
    pred_col: str = "P_UP"
    proba_col: Optional[str] = None  # optional


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents= True, exist_ok= True)


def save_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    ticker: str,
    cfg: EvidentlyConfig = EvidentlyConfig(),
) -> str:
    out_dir = Path(cfg.output_dir)
    _ensure_dir(out_dir)

    required = {cfg.target_col, cfg.pred_col}
    miss_ref = required - set(reference_df.columns)
    miss_cur = required - set(current_df.columns)
    if miss_ref:
        raise ValueError(f"Reference DF missing columns: {sorted(miss_ref)}")
    if miss_cur:
        raise ValueError(f"Current DF missing columns: {sorted(miss_cur)}")

    report = Report(metrics= [
        DataDriftPreset(),
        ClassificationPreset(),
    ])

    # In 0.7.x, mapping is commonly done via string keys (works in practice).
    report.run(
        reference_data= reference_df,
        current_data= current_df,
        column_mapping= {
            "target": cfg.target_col,
            "prediction": cfg.pred_col,
        },
    )

    report_path = out_dir / f"{cfg.report_name_prefix}_{ticker}.html"
    report.save_html(str(report_path))
    return str(report_path)