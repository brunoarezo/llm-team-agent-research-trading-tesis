import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 150, "int"),
    "vol_len": (5, 50, "int"),
    "vol_pct": (30, 80, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, ma_len, vol_len, vol_pct, hold_bars):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_len, min_periods=vol_len).std()

    vol_rank = realized_vol.rolling(250, min_periods=vol_len).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank * 100.0
    out["above_sma"] = close > sma
    out["low_vol_state"] = out["vol_rank_pct"] < vol_pct
    return out


def generate_signals(df, ma_len, vol_len, vol_pct, hold_bars):
    ind = indicators(df, ma_len, vol_len, vol_pct, hold_bars)
    close = df["close"]

    above_sma = ind["above_sma"].fillna(False)
    low_vol = ind["low_vol_state"].fillna(False)

    valid = ind["sma"].notna() & ind["vol_rank_pct"].notna()

    raw_entry = above_sma & low_vol & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = ind["sma"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            break_condition = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            time_condition = bars_in_trade >= hold_bars
            if break_condition or time_condition:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits