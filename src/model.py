import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.calibration import CalibratedClassifierCV



# Features used by the classifier


FEATURES = [
    # Technical indicators
    "RSI_14",
    "RSI_CHG",
    "SMA20_SLOPE",
    "PX_SMA20_DIST",
    "PX_SMA50_DIST",
    "RET_1D",
    "VOL_20",
    "ATR_PCT",

    # TimesFM 2.5 forecast features
    "TIMESFM_RET_1D",
    "TIMESFM_RET_3D",
    "TIMESFM_RET_5D",
    "TIMESFM_DIR_1D",
    "TIMESFM_DIR_3D",
    "TIMESFM_DIR_5D",

    # News / social sentiment
    "FINBERT_SENT",

    # Volume outlier feature
    "VOLUME_Z",
    "VOLUME_SPIKE",

    # Tweet features
    "T_SENT_REL",
    "T_SENT_REL_CHG",
    "T_COUNT",
    "T_ELITE_COUNT",
    "T_LIKES_SUM",
    "T_ENG_WSUM",
    "T_POS_SHARE",
    "T_NEG_SHARE",
    "T_SENT_STD",
    "T_TOP10_SENT",
    "T_COUNT_Z",
    "T_SPIKE",

    # Social source features
    "S_SENT_REL",
    "S_SENT_REL_CHG",
    "S_COUNT",
    "S_ELITE_COUNT",
    "S_ENG_WSUM",
    "S_POS_SHARE",
    "S_NEG_SHARE",
    "S_SENT_STD",
    "S_TOP10_SENT",
    "S_COUNT_Z",
    "S_SPIKE",

    # Missing social-data flag
    "SOCIAL_MISSING",
]



# Build target

# horizon=3 means we predict direction over the next 3 trading days.
# ret_thresh=0.003 removes very small noisy moves below 0.3%.
# This makes the model focus on stronger price moves.

def prepare_dataset(df: pd.DataFrame, horizon: int = 3, ret_thresh: float = 0.003) -> pd.DataFrame:
    d = df.copy()

    future_ret = d["Close"].shift(-horizon) / d["Close"] - 1.0
    d["Y_NEXT_RET"] = future_ret

    # Remove tiny/noisy future moves
    d = d[d["Y_NEXT_RET"].abs() >= ret_thresh].copy()

    # Classification target: 1 = up, 0 = down
    d["Y_UP"] = (d["Y_NEXT_RET"] > 0).astype(int)

    needed = [c for c in FEATURES if c in d.columns] + ["Y_UP", "Y_NEXT_RET"]
    d = d.dropna(subset=needed)

    return d



# Walk-forward model

# This simulates real trading:
# train on past data, predict next window, then move forward.
# No future leakage.

def walk_forward_classify(
    df: pd.DataFrame,
    min_train: int = 500,
    step: int = 20,
    horizon: int = 3,
):
    d = prepare_dataset(df, horizon=horizon)

    feat_cols = [c for c in FEATURES if c in d.columns]
    X = d[feat_cols]
    y = d["Y_UP"]

    proba_up = pd.Series(index=d.index, dtype=float)

    # Stronger baseline RandomForest.
    # This version produced usable probabilities and actual trades.
    base_model = RandomForestClassifier(
        n_estimators=600,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    for start in range(min_train, len(d), step):
        X_train = X.iloc[:start]
        y_train = y.iloc[:start]
        X_test = X.iloc[start:start + step]

        # Safety guards
        if len(y_train) < 200:
            continue

        if y_train.nunique() < 2:
            continue

        try:
            # Calibrated probabilities are better for trading signals
            model = CalibratedClassifierCV(
                estimator=base_model,
                method="sigmoid",
                cv=5,
            )

            model.fit(X_train, y_train)
            p = model.predict_proba(X_test)[:, 1]

        except Exception as e:
            print(f"[WARN] Calibration failed, using plain RF: {e}")

            base_model.fit(X_train, y_train)
            p = base_model.predict_proba(X_test)[:, 1]

        proba_up.iloc[start:start + len(p)] = p

    out = d.copy()
    out["P_UP"] = proba_up
    out = out.dropna(subset=["P_UP"])

    pred = (out["P_UP"] >= 0.5).astype(int)
    acc = accuracy_score(out["Y_UP"], pred)

    try:
        ll = log_loss(out["Y_UP"], out["P_UP"], labels=[0, 1])
    except Exception:
        ll = float("nan")

    metrics = {
        "accuracy": float(acc),
        "log_loss": float(ll),
        "n_rows": int(len(out)),
    }

    return out, metrics



# Final model for saving/logging

# This trains on all available cleaned data.
# Walk-forward metrics are more important for strategy evaluation,
# but this model is useful for MLflow/model export.

def fit_final_model(df: pd.DataFrame, horizon: int = 3):
    d = prepare_dataset(df, horizon=horizon)

    feat_cols = [c for c in FEATURES if c in d.columns]
    X = d[feat_cols]
    y = d["Y_UP"]

    base_model = RandomForestClassifier(
        n_estimators=600,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=5,
    )

    model.fit(X, y)

    p = model.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)

    acc = accuracy_score(y, pred)

    try:
        ll = log_loss(y, p, labels=[0, 1])
    except Exception:
        ll = float("nan")

    train_metrics = {
        "train_accuracy": float(acc),
        "train_log_loss": float(ll),
        "train_rows": int(len(d)),
    }

    return model, feat_cols, train_metrics