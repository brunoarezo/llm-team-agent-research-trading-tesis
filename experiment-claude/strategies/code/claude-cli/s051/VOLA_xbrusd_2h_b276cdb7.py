import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_barras": (2, 20, "int"),
    "pos_cierre": (0.2, 0.5, "float"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, k_rango, stop_atr, hold_barras, pos_cierre):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    atr = _atr(df, n_atr)
    rango = high - low

    rango_rel = rango / atr

    denom = rango.replace(0, np.nan)
    pos_en_rango = (close - low) / denom

    es_bajista = close < open_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango"] = rango
    out["rango_rel_atr"] = rango_rel
    out["pos_en_rango"] = pos_en_rango
    out["es_bajista"] = es_bajista.astype(float)

    return out


def generate_signals(df, n_atr, k_rango, stop_atr, hold_barras, pos_cierre):
    ind = indicators(df, n_atr, k_rango, stop_atr, hold_barras, pos_cierre)

    close = df["close"]
    open_ = df["open"]

    es_bajista = close < open_
    rango_amplio = ind["rango_rel_atr"] > k_rango
    cierre_bajo = ind["pos_en_rango"] <= pos_cierre

    entries = (es_bajista & rango_amplio & cierre_bajo).fillna(False)
    entries = entries.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            stop_nivel = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_nivel)) and (close_vals[i] < stop_nivel)
            hit_tiempo = bars_in_pos >= hold_barras

            if hit_stop or hit_tiempo:
                exits_vals[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
            continue

        if entries_vals[i] and not np.isnan(atr_vals[i]):
            in_pos = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_in_pos = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits