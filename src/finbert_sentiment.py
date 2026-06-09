import os
import hashlib
import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch import amp

MODEL_NAME = "ProsusAI/finbert"
LABELS = ["negative", "neutral", "positive"]
BEST_FINBERT_BS = None

_tokenizer = None
_model = None
_device = None

def _get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CACHE_DIR = "data/cache"
CACHE_PATH = os.path.join(CACHE_DIR, "finbert_cache.parquet")

def _norm_for_cache(t: str) -> str:
    # Keep it simple; you can reuse your URL removal if you want
    t = str(t).strip().lower()
    t = " ".join(t.split())
    return t

def _hash_text(t: str) -> str:
    return hashlib.md5(t.encode("utf-8")).hexdigest()

def _load_cache() -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(CACHE_PATH):
        try:
            return pd.read_parquet(CACHE_PATH)
        except Exception:
            pass
    return pd.DataFrame(columns=["h", "sent"])

def _save_cache(cache_df: pd.DataFrame) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_df = cache_df.drop_duplicates("h", keep="last")
    cache_df.to_parquet(CACHE_PATH, index=False)

def _load():
    global _tokenizer, _model, _device
    if _tokenizer is None:
        _device = _get_device()
        print(f"[FinBERT] device={_device} |"
              f" cuda_available={torch.cuda.is_available()} |"
              f" gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.to(_device)
        _model.eval()

def finbert_best_batch_size(
    max_length: int = 256,
    fp16: bool = True,
    candidates=(8, 16, 32, 64, 96, 128, 160, 192, 256),
    warmup_steps: int = 2,
    steps: int = 10,
) -> int:
    """
    Benchmarks inference throughput and returns best batch size (highest samples/sec)
    without OOM on the current GPU.
    """
    _load()
    if _device.type != "cuda":
        return 32  # CPU fallback

    # Dummy texts (length matters because tokenization+attention cost depends on max_length)
    texts = ["earnings guidance revenue margin profit"] * (max(candidates) * (warmup_steps + steps))

    best_bs = candidates[0]
    best_thr = 0.0

    use_amp = bool(fp16 and _device.type == "cuda")

    for bs in candidates:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # warmup
            with torch.inference_mode():
                for w in range(warmup_steps):
                    batch = texts[w*bs:(w+1)*bs]
                    enc = _tokenizer(batch,
                                     truncation= True,
                                     padding= True,
                                     return_tensors= "pt",
                                     max_length= max_length)
                    enc = {k: v.to(_device) for k, v in enc.items()}
                    if use_amp:
                        with amp.autocast(device_type= "cuda", dtype= torch.float16):
                            _ = _model(**enc).logits
                    else:
                        _ = _model(**enc).logits
            torch.cuda.synchronize()

            # timed
            import time
            t0 = time.time()
            n = 0
            with torch.inference_mode():
                for s in range(steps):
                    batch = texts[(warmup_steps+s)*bs:(warmup_steps+s+1)*bs]
                    enc = _tokenizer(batch,
                                     truncation= True,
                                     padding= True,
                                     return_tensors= "pt",
                                     max_length= max_length)
                    enc = {k: v.to(_device) for k, v in enc.items()}
                    if use_amp:
                        with amp.autocast(device_type= "cuda", dtype= torch.float16):
                            _ = _model(**enc).logits
                    else:
                        _ = _model(**enc).logits
                    n += len(batch)
            torch.cuda.synchronize()
            dt = time.time() - t0
            thr = n / max(dt, 1e-9)

            if thr > best_thr:
                best_thr = thr
                best_bs = bs

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                break
            raise

    print(f"[FinBERT] best_batch_size={best_bs} (max_length={max_length}, fp16={fp16})")
    return best_bs

@torch.inference_mode()
def finbert_score(texts, batch_size=128, max_length=256, fp16= True, use_cache= True):
    global BEST_FINBERT_BS

    _load()

    if batch_size is None:
        if BEST_FINBERT_BS is None:
            BEST_FINBERT_BS = finbert_best_batch_size(max_length= max_length, fp16= fp16)
        batch_size = BEST_FINBERT_BS


    if texts is None or len(texts) == 0:
        return np.array([], dtype= float)

    # Caching layer
    if use_cache:
        cache_df = _load_cache()
        cache_map = dict(zip(cache_df["h"].astype(str), cache_df["sent"].astype(float)))

        normed = [_norm_for_cache(t) for t in texts]
        hs = [_hash_text(t) for t in normed]

        out = np.empty(len(texts), dtype= float)
        missing_idx = [i for i, h in enumerate(hs) if h not in cache_map]

        # Fill known
        for i, h in enumerate(hs):
            if h in cache_map:
                out[i] = cache_map[h]

        # Score only missing
        if missing_idx:
            missing_texts = [texts[i] for i in missing_idx]

            # Run the original batching logic on missing only
            scores = []
            use_amp = bool(fp16 and _device.type == "cuda")

            for j in range(0, len(missing_texts), batch_size):
                batch = list(map(str, missing_texts[j:j + batch_size]))
                enc = _tokenizer(batch,
                                 truncation= True,
                                 padding= True,
                                 return_tensors= "pt",
                                 max_length= max_length)
                enc = {k: v.to(_device) for k, v in enc.items()}

                if use_amp:
                    with amp.autocast(device_type= "cuda", dtype= torch.float16):
                        logits = _model(**enc).logits
                else:
                    logits = _model(**enc).logits

                probs = torch.softmax(logits, dim= 1).float().cpu().numpy()
                s = probs[:, LABELS.index("positive")] - probs[:, LABELS.index("negative")]
                scores.extend(s.tolist())

            scores = np.array(scores, dtype= float)

            # write back into output + cache
            new_rows = []
            for k, i in enumerate(missing_idx):
                out[i] = scores[k]
                new_rows.append({"h": hs[i], "sent": float(scores[k])})

            cache_df = pd.concat([cache_df, pd.DataFrame(new_rows)], ignore_index= True)
            _save_cache(cache_df)

        return out

    # No cache mode: original behavior
    scores = []
    use_amp = bool(fp16 and _device.type == "cuda")

    for i in range(0, len(texts), batch_size):
        batch = list(map(str, texts[i:i + batch_size]))
        enc = _tokenizer(batch,
                         truncation= True,
                         padding= True,
                         return_tensors= "pt",
                         max_length= max_length)
        enc = {k: v.to(_device) for k, v in enc.items()}

        if use_amp:
            with amp.autocast(device_type= "cuda", dtype= torch.float16):
                logits = _model(**enc).logits
        else:
            logits = _model(**enc).logits

        probs = torch.softmax(logits, dim= 1).float().cpu().numpy()
        s = probs[:, LABELS.index("positive")] - probs[:, LABELS.index("negative")]
        scores.extend(s.tolist())

    return np.array(scores, dtype= float)

def load_and_score_news(csv_path: str) -> pd.DataFrame:
    news = pd.read_csv(csv_path, parse_dates= ["date"])
    news["sent_score"] = finbert_score(news["text"].astype(str).tolist())
    daily = news.groupby(news["date"].dt.date)["sent_score"].mean()
    daily.index = pd.to_datetime(daily.index)
    return daily.to_frame("FINBERT_SENT")

