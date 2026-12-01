import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "er_n": (10, 60, "int"),
    "er_min": (0.25, 0.65, "float"),
    "atr_n": (7, 30, "int"),
    "vol_pct": (0.3, 0.7, "float"),
}


def indicators(df, ma_n, er_n, er_min, atr_n, vol_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    net_change = (close - close.shift(er_n)).abs()
    gross_change = close.diff().abs().rolling(er_n, min_periods=er_n).sum()
    er = net_change / gross_change.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_ratio = atr / close

    vol_rank = atr_ratio.rolling(500, min_periods=atr_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["er"] = er
    out["atr_ratio"] = atr_ratio
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df, ma_n, er_n, er_min, atr_n, vol_pct):
    ind = indicators(df, ma_n, er_n, er_min, atr_n, vol_pct)
    close = df["close"]

    above_ma = close > ind["sma"]
    clean_path = ind["er"] > er_min
    contained_vol = ind["vol_rank"] < vol_pct

    entries = above_ma & clean_path & contained_vol
    entries = entries.fillna(False)

    exit_ma = close < ind["sma"]
    exit_er = ind["er"] < (er_min / 2.0)
    exits = (exit_ma | exit_er).fillna(False)

    valid = ind["sma"].notna() & ind["er"].notna() & ind["vol_rank"].notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits