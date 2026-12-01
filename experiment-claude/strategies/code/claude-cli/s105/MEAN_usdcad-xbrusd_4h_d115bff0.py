import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_up": (5, 60, "int"),
    "atr_n": (5, 30, "int"),
    "up_k": (0.5, 4.0, "float"),
    "give_frac": (0.3, 0.9, "float"),
    "ma_n": (10, 100, "int"),
}

_HOLD_MAX_BARS = 60


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _max_rise_and_giveback(close_arr, n_up):
    n = len(close_arr)
    best_rise = np.full(n, np.nan)
    giveback = np.full(n, np.nan)
    for t in range(n):
        start = max(0, t - n_up + 1)
        window = close_arr[start:t + 1]
        m = len(window)
        if m < 2:
            continue
        running_min = window[0]
        br = -np.inf
        peak = window[0]
        for i in range(1, m):
            v = window[i]
            rise = v - running_min
            if rise > br:
                br = rise
                peak = v
            if v < running_min:
                running_min = v
        best_rise[t] = br
        giveback[t] = peak - window[-1]
    return best_rise, giveback


def indicators(df_a, df_b, n_up, atr_n, up_k, give_frac, ma_n):
    idx = df_a.index
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    tr_b = _true_range(df_b.reindex(idx))
    atr_b = tr_b.rolling(atr_n, min_periods=atr_n).mean()

    best_rise_arr, giveback_arr = _max_rise_and_giveback(close_b.to_numpy(), n_up)
    best_rise = pd.Series(best_rise_arr, index=idx)
    giveback = pd.Series(giveback_arr, index=idx)

    best_rise_safe = best_rise.replace(0, np.nan)
    giveback_ratio = pd.Series(
        np.where(best_rise > 0, giveback / best_rise_safe, np.nan), index=idx
    )

    ma_a = close_a.rolling(ma_n, min_periods=ma_n).mean()

    subida_umbral = up_k * atr_b
    subida_desvanecida = (
        (best_rise > subida_umbral)
        & (giveback >= give_frac * best_rise)
        & (best_rise > 0)
    )
    below_ma = close_a < ma_a
    above_ma = close_a > ma_a

    out = pd.DataFrame(
        {
            "close_usdcad": close_a,
            "close_xbrusd": close_b,
            "atr_xbrusd": atr_b,
            "best_rise_xbrusd": best_rise,
            "giveback_xbrusd": giveback,
            "giveback_ratio": giveback_ratio,
            "subida_umbral": subida_umbral,
            "ma_usdcad": ma_a,
            "below_ma": below_ma.astype(float),
            "above_ma": above_ma.astype(float),
            "subida_desvanecida": subida_desvanecida.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_up, atr_n, up_k, give_frac, ma_n):
    ind = indicators(df_a, df_b, n_up, atr_n, up_k, give_frac, ma_n)
    idx = df_a.index
    n = len(idx)

    raw_entry = ((ind["subida_desvanecida"] > 0.5) & (ind["below_ma"] > 0.5)).fillna(False).to_numpy()
    above_ma = (ind["above_ma"] > 0.5).fillna(False).to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for t in range(n):
        if in_position:
            bars_held += 1
            if above_ma[t] or bars_held >= _HOLD_MAX_BARS:
                salidas_largo[t] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[t]:
                entradas_largo[t] = True
                in_position = True
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto