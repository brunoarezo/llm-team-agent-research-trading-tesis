import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "n_intra": (3, 12, "int"),
    "n_atr": (8, 30, "int"),
    "umbral_ret": (0.3, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, hora_entrada, n_intra, n_atr, umbral_ret, hold_bars):
    close = df["close"]

    ret_intra = close - close.shift(n_intra)
    atr = _atr(df, n_atr)
    ret_atr = ret_intra / atr.replace(0, np.nan)

    hora = pd.Series(df.index.hour, index=df.index)
    en_ventana = (hora == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_intra"] = ret_intra
    out["atr"] = atr
    out["ret_atr"] = ret_atr
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df, hora_entrada, n_intra, n_atr, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, n_intra, n_atr, umbral_ret, hold_bars)

    en_ventana = ind["en_ventana"] == 1
    debilidad = ind["ret_atr"] < -umbral_ret

    entries = (en_ventana & debilidad).fillna(False)

    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits