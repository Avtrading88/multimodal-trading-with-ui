import pandas as pd

def show_oversold(path, rsi_col="RSI_14", level=10):

    df = pd.read_csv(path, parse_dates= ["Date"]).set_index("Date")

    oversold = df[df[rsi_col] <= level][[rsi_col, "Close"]].copy()
    oversold = oversold.sort_index()

    print(f"\n{path}")
    print(f"Oversold days (RSI <= {level}): {len(oversold)}")
    print(oversold.tail(30))  # show last 30 oversold dates

    # Save full list
    out_path = path.replace(".csv", f"_RSI_oversold_le_{level}.csv")
    oversold.to_csv(out_path)
    print("Saved:", out_path)

show_oversold("outputs/equity_VOW3_DE.csv", level= 30)
show_oversold("outputs/equity_ZIM.csv", level= 30)
show_oversold("outputs/equity_SYK.csv", level= 30)
