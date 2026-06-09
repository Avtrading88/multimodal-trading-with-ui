# timesfm_features.py

import os
import numpy as np
import pandas as pd
import torch


TIMESFM_MODEL_NAME = "google/timesfm-2.5-200m-transformers"


def _extract_mean_forecast(outputs) -> np.ndarray:
    """
    Robustly extract mean_predictions from TimesFM output.
    Expected shape is usually: [batch, horizon].
    """
    preds = outputs.mean_predictions

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().float().numpy()

    preds = np.asarray(preds)

    if preds.ndim == 1:
        return preds

    if preds.ndim == 2:
        return preds[0]

    # fallback: flatten all but horizon
    return preds.reshape(-1, preds.shape[-1])[0]


def build_timesfm_features(
    df: pd.DataFrame,
    ticker: str,
    prediction_length: int = 5,
    min_context: int = 750,
    context_len: int = 1024,
    step: int = 20,
    cache_dir: str = "data/cache",
) -> pd.DataFrame:
    """
    Walk-forward TimesFM 2.5 feature builder.

    No leakage:
    - At each forecast date, TimesFM only sees historical Close prices up to that date.
    - Forecasts are converted into model features.
    """

    os.makedirs(cache_dir, exist_ok=True)

    cache_path = os.path.join(
        cache_dir,
        f"timesfm25_{ticker.replace('.', '_')}_pl{prediction_length}_ctx{context_len}_step{step}.csv"
    )

    if os.path.exists(cache_path):
        print(f"[TimesFM-2.5] Loading cached features: {cache_path}")
        out = pd.read_csv(cache_path, parse_dates=["Date"]).set_index("Date")
        return out

    try:
        from transformers import TimesFm2_5ModelForPrediction
    except Exception as e:
        print(f"[TimesFM-2.5 WARN] Import failed: {e}")
        return pd.DataFrame(index=df.index)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TimesFM-2.5] Loading {TIMESFM_MODEL_NAME} on {device}")

    model = TimesFm2_5ModelForPrediction.from_pretrained(
        TIMESFM_MODEL_NAME,
        device_map="auto" if device == "cuda" else None,
    )

    model = model.to(torch.float32).eval()

    d = df.copy().sort_index()
    d.index = pd.to_datetime(d.index)

    close = pd.to_numeric(d["Close"], errors="coerce").dropna()

    rows = []

    for end in range(min_context, len(close), step):
        hist = close.iloc[:end].copy()

        # Use only the last context_len values
        hist = hist.iloc[-context_len:]

        current_close = float(hist.iloc[-1])
        date = hist.index[-1]

        past_tensor = torch.tensor(
            hist.values.astype(np.float32),
            dtype=torch.float32,
            device=model.device,
        )

        try:
            with torch.no_grad():
                outputs = model(
                    past_values=[past_tensor],
                    forecast_context_len=context_len,
                    return_dict=True,
                )

            pred = _extract_mean_forecast(outputs)

            if len(pred) < prediction_length:
                print(f"[TimesFM-2.5 WARN] Forecast too short at {date.date()}: {len(pred)}")
                continue

            f1 = float(pred[0])
            f3 = float(pred[min(2, prediction_length - 1)])
            f5 = float(pred[min(4, prediction_length - 1)])

            rows.append({
                "Date": date,

                "TIMESFM_FCST_1D": f1,
                "TIMESFM_FCST_3D": f3,
                "TIMESFM_FCST_5D": f5,

                "TIMESFM_RET_1D": (f1 / current_close) - 1.0,
                "TIMESFM_RET_3D": (f3 / current_close) - 1.0,
                "TIMESFM_RET_5D": (f5 / current_close) - 1.0,

                "TIMESFM_DIR_1D": np.sign((f1 / current_close) - 1.0),
                "TIMESFM_DIR_3D": np.sign((f3 / current_close) - 1.0),
                "TIMESFM_DIR_5D": np.sign((f5 / current_close) - 1.0),
            })

        except Exception as e:
            print(f"[TimesFM-2.5 WARN] Failed at {date.date()}: {e}")

    if not rows:
        print("[TimesFM-2.5 WARN] No TimesFM features created.")
        return pd.DataFrame(index=df.index)

    feat = pd.DataFrame(rows).set_index("Date").sort_index()

    # Reindex to your normal trading dataframe and forward-fill between forecast dates
    feat = feat.reindex(d.index).ffill()

    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    feat.to_csv(cache_path)
    print(f"[TimesFM-2.5] Saved features: {cache_path}")

    return feat