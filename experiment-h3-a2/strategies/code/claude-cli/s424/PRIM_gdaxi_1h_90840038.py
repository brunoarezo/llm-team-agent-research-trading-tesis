import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_fast": (12, 48, "int"),
    "v_slow": (240, 1000, "int"),
    "vc_in": (0.6, 0.95, "float"),
    "vc_out": (1.0, 1.6, "float"),
    "ma_slow": (100, 500, "int"),
}


def indicators(df, v_fast, v_slow, vc_in, vc_out, ma_slow):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    tr_fast = tr.rolling(v_fast, min_periods=v_fast).mean()
    tr_slow = tr.rolling(v_slow, min_periods=v_slow).mean()

    vc = tr_fast / tr_slow

    sma_slow = close.rolling(ma_slow, min_periods=ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_fast"] = tr_fast
    out["tr_slow"] = tr_slow
    out["vc"] = vc
    out["sma_slow"] = sma_slow
    out["close"] = close
    return out


def generate_signals(df, v_fast, v_slow, vc_in, vc_out, ma_slow):
    ind = indicators(df, v_fast, v_slow, vc_in, vc_out, ma_slow)
    vc = ind["vc"]
    sma_slow = ind["sma_slow"]
    close = df["close"]

    valid = vc.notna() & sma_slow.notna()

    entries = valid & (vc < vc_in) & (close > sma_slow)
    exits = valid & ((vc > vc_out) | (close < sma_slow))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits