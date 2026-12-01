import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),        # ventana para ATR y mediana de rango verdadero
    "exp_mult": (1.2, 4.0, "float"),  # múltiplo de ATR que define una barra de expansión
    "ret_min": (0.5, 3.0, "float"),   # umbral del retorno de la barra, en desv. típicas de 200 barras
    "pos_max": (0.15, 0.5, "float"),  # fracción máxima del rango donde debe cerrar la barra (tercio inferior ~0.33)
    "hold_max": (5, 60, "int"),       # barras máximas en posición si no llega la contracción
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, exp_mult, ret_min, pos_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)

    # Baseline de volatilidad calculada solo con barras pasadas (excluye la barra actual)
    atr_prev = tr.rolling(n_atr).mean().shift(1)
    median_tr_prev = tr.rolling(n_atr).median().shift(1)

    ret = close.pct_change()
    ret_std_prev = ret.rolling(200).std().shift(1)

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["median_tr_prev"] = median_tr_prev
    out["ret"] = ret
    out["ret_std_prev"] = ret_std_prev
    out["close_pos"] = close_pos
    out["expansion_ratio"] = tr / atr_prev
    out["ret_z"] = ret / ret_std_prev
    return out


def generate_signals(df, n_atr, exp_mult, ret_min, pos_max, hold_max):
    ind = indicators(df, n_atr, exp_mult, ret_min, pos_max, hold_max)

    tr = ind["true_range"]
    atr_prev = ind["atr_prev"]
    median_tr_prev = ind["median_tr_prev"]
    ret = ind["ret"]
    ret_std_prev = ind["ret_std_prev"]
    close_pos = ind["close_pos"]

    raw_entries = (
        (tr > exp_mult * atr_prev)
        & (close_pos <= pos_max)
        & (ret < -ret_min * ret_std_prev)
    ).fillna(False)

    contraction = (tr < median_tr_prev).fillna(False)

    entries_arr = raw_entries.to_numpy()
    contraction_arr = contraction.to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)
    final_entries_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            if contraction_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_held = 0
        else:
            if entries_arr[i]:
                final_entries_arr[i] = True
                in_pos = True
                bars_held = 0

    entries = pd.Series(final_entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits