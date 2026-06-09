from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from run_pipeline import run_pipeline_for_ticker

app = FastAPI(title= "Trading Pipeline API")


# Allow your React frontend to call this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials= True,
    allow_methods= ["*"],
    allow_headers= ["*"],
)


class RunRequest(BaseModel):
    ticker: str


@app.get("/")
def root():
    return {"status": "ok", "message": "Trading API is running"}


@app.post("/run")
def run(req: RunRequest):
    """
    Runs the pipeline for one ticker (ex: AAPL, NVDA, BTC-USD)
    and returns metrics + chart series for the UI.
    """
    try:
        result = run_pipeline_for_ticker(req.ticker, return_series=True)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code= 400, detail= str(e))
    except Exception as e:
        raise HTTPException(status_code= 500, detail= str(e))

@app.get("/backtest")
def backtest(ticker: str, tf: str = "1y", sma: int = 20, ema: int = 50):
    try:
        result = run_pipeline_for_ticker(ticker, return_series= True)
        return result
    except Exception as e:
        raise HTTPException(status_code= 500, detail= str(e))


