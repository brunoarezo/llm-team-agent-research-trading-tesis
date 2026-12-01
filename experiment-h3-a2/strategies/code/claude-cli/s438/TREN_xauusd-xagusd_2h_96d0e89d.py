import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "fast_span": (5, 40, "int"),
    "slow_span": (40, 220, "int"),
    "band_sd": (0.0, 1.5, "float"),
    "vol_lookback": (40, 300, "int"),
    "giveback_sd": (0.5, 4.0, "float"),
}


def _common_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return idx, r


def indicators(df_a, df_b, fast_span, slow_span, band_sd, vol_lookback, giveback_sd):
    idx, r = _common_ratio(df_a, df_b)

    ema_fast = r.ewm(span=fast_span, adjust=False).mean()
    ema_slow = r.ewm(span=slow_span, adjust=False).mean()
    diff = ema_fast - ema_slow

    dr = r.diff()
    sd = dr.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    scale = math.sqrt(slow_span)
    band = band_sd * sd * scale
    giveback_band = giveback_sd * sd * scale

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["diff"] = diff
    out["sd"] = sd
    out["band"] = band
    out["giveback_band"] = giveback_band
    return out


def generate_signals(df_a, df_b, fast_span, slow_span, band_sd, vol_lookback, giveback_sd):
    ind = indicators(df_a, df_b, fast_span, slow_span, band_sd, vol_lookback, giveback_sd)
    idx = ind.index

    r = ind["r"].values
    diff = ind["diff"].values
    band = ind["band"].values
    giveback_band = ind["giveback_band"].values

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    best_r = np.nan

    for t in range(n):
        d = diff[t]
        b = band[t]
        gb = giveback_band[t]
        rt = r[t]

        if np.isnan(d) or np.isnan(b) or np.isnan(gb):
            continue

        if pos == 0:
            if d > b:
                pos = 1
                best_r = rt
                entries_long[t] = True
            elif d < -b:
                pos = -1
                best_r = rt
                entries_short[t] = True

        elif pos == 1:
            if rt > best_r:
                best_r = rt
            if abs(d) <= b:
                exits_long[t] = True
                pos = 0
                best_r = np.nan
            elif (best_r - rt) > gb:
                exits_long[t] = True
                pos = 0
                best_r = np.nan

        elif pos == -1:
            if rt < best_r:
                best_r = rt
            if abs(d) <= b:
                exits_short[t] = True
                pos = 0
                best_r = np.nan
            elif (rt - best_r) > gb:
                exits_short[t] = True
                pos = 0
                best_r = np.nan

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto