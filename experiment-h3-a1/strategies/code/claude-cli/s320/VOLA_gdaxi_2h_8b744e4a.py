import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (30, 100, "int"),
    "ratio_comp": (0.4, 0.9, "float"),
    "mult_stop": (1.0, 4.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_corto, n_largo, ratio_comp, mult_stop, hold_bars):
    tr = _true_range(df)

    atr_corto = tr.rolling(n_corto).mean().shift(1)
    atr_largo = tr.rolling(n_largo).mean().shift(1)
    ratio = atr_corto / atr_largo

    compresion = ratio < ratio_comp

    max_high_prev = df["high"].rolling(n_corto).max().shift(1)

    rango = df["high"] - df["low"]
    pos_cierre = (df["close"] - df["low"]) / rango.replace(0, np.nan)

    ma_corto = df["close"].rolling(n_corto).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_vol"] = ratio
    out["compresion"] = compresion.astype(float)
    out["max_high_prev"] = max_high_prev
    out["pos_cierre"] = pos_cierre
    out["ma_corto"] = ma_corto

    return out


def generate_signals(df, n_corto, n_largo, ratio_comp, mult_stop, hold_bars):
    ind = indicators(df, n_corto, n_largo, ratio_comp, mult_stop, hold_bars)

    compresion_prev = ind["compresion"].shift(1).fillna(0).astype(bool)
    ruptura = df["close"] > ind["max_high_prev"]
    cuerpo_fuerte = ind["pos_cierre"] > 0.66

    entries = (compresion_prev & ruptura & cuerpo_fuerte).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    ma_corto = ind["ma_corto"].values
    atr_corto_arr = ind["atr_corto"].values
    entries_arr = entries.values

    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if entry_idx == -1:
            if entries_arr[i]:
                entry_idx = i
                entry_price = close[i]
                stop_ref = atr_corto_arr[i]
                if np.isnan(stop_ref):
                    stop_price = -np.inf
                else:
                    stop_price = entry_price - mult_stop * stop_ref
        else:
            bars_held = i - entry_idx
            cond_ma = (not np.isnan(ma_corto[i])) and (close[i] < ma_corto[i])
            cond_hold = bars_held >= hold_bars
            cond_stop = close[i] < stop_price

            if cond_ma or cond_hold or cond_stop:
                exits.iloc[i] = True
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits