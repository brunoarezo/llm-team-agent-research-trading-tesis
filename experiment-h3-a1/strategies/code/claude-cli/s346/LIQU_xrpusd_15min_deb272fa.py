import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb": (5, 30, "int"),
    "k_caida": (0.5, 3.0, "float"),
    "wick_frac": (0.3, 0.8, "float"),
    "rec_frac": (0.3, 0.9, "float"),
    "hold_max": (4, 96, "int"),
}


def _atr(df, lb):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(lb, min_periods=lb).mean()


def indicators(df, lb, k_caida, wick_frac, rec_frac, hold_max):
    atr = _atr(df, lb)
    ref_high = df["high"].rolling(lb, min_periods=lb).max().shift(1)
    caida = (df["close"] - ref_high) / atr
    rango = (df["high"] - df["low"]).replace(0, np.nan)
    mecha_inf = (df["close"] - df["low"]) / rango
    por_encima_medio = df["close"] >= (df["high"] + df["low"]) / 2.0
    es_finde = df.index.dayofweek >= 5

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_high"] = ref_high
    out["caida"] = caida
    out["mecha_inf_frac"] = mecha_inf
    out["por_encima_medio"] = por_encima_medio.astype(float)
    out["es_finde"] = pd.Series(es_finde, index=df.index).astype(float)
    return out


def generate_signals(df, lb, k_caida, wick_frac, rec_frac, hold_max):
    ind = indicators(df, lb, k_caida, wick_frac, rec_frac, hold_max)

    caida = ind["caida"]
    ref_high = ind["ref_high"]
    es_finde = ind["es_finde"] >= 0.5
    rango = (df["high"] - df["low"])
    mecha_cond = (df["close"] - df["low"]) >= (wick_frac * rango)
    por_encima_medio = ind["por_encima_medio"] >= 0.5

    cond_caida = caida <= -k_caida
    valid = caida.notna() & ref_high.notna() & rango.gt(0)

    entries_raw = es_finde & cond_caida & mecha_cond & por_encima_medio & valid
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low_vals = df["low"].to_numpy()
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    ref_high_vals = ref_high.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    in_pos = False
    entry_idx = -1
    entry_low = np.nan
    entry_ref_high = np.nan

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                in_pos = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_ref_high = ref_high_vals[i]
                entries.iloc[i] = True
        else:
            tramo = entry_ref_high - entry_low
            target = entry_low + rec_frac * tramo if tramo > 0 else entry_ref_high
            bars_held = i - entry_idx
            hit_target = close_vals[i] >= target
            hit_time = bars_held >= hold_max
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                entry_low = np.nan
                entry_ref_high = np.nan

    return entries, exits