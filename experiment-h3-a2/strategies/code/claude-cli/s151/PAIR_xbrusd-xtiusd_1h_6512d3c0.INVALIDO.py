import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "d_in": (0.5, 4.0, "float"),
    "d_out": (0.0, 2.0, "float"),
    "drift_max": (0.005, 0.2, "float"),
    "hold_max": (5, 200, "int"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, lookback, d_in, d_out, drift_max, hold_max):
    idx = _common_index(df_a, df_b)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    s = log_a - log_b

    m = s.rolling(lookback, min_periods=lookback).mean()
    drift = m - m.shift(lookback)

    atr_a = _atr(a, 14)
    atr_b = _atr(b, 14)
    vol_a = atr_a / a["close"]
    vol_b = atr_b / b["close"]
    denom = vol_a + vol_b

    d = (s - m) / denom

    out = pd.DataFrame(
        {
            "s": s,
            "m": m,
            "drift": drift,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "vol_a": vol_a,
            "vol_b": vol_b,
            "denom": denom,
            "d": d,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, d_in, d_out, drift_max, hold_max):
    idx = _common_index(df_a, df_b)
    ind = indicators(df_a, df_b, lookback, d_in, d_out, drift_max, hold_max)

    d = ind["d"].values
    drift = ind["drift"].values
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    for i in range(n):
        di = d[i]
        dr = drift[i]

        if np.isnan(di) or np.isnan(dr):
            continue

        drift_ok = abs(dr) < drift_max

        if position == 0:
            if drift_ok and di < -d_in:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif drift_ok and di > d_in:
                entries_short[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if abs(di) < d_out or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if abs(di) < d_out or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short