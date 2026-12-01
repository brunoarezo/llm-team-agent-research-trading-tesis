import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_compresion": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "ratio_compresion": (0.3, 0.95, "float"),
    "mult_expansion": (1.2, 4.0, "float"),
    "objetivo_atr": (0.3, 2.5, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)  # dato pasado, no futuro
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_compresion, n_atr, ratio_compresion, mult_expansion, objetivo_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    R_compresion = tr.rolling(window=n_compresion, min_periods=n_compresion).mean()
    A_atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    ratio_R_A = R_compresion / A_atr

    rango_barra = (high - low).replace(0, np.nan)
    pos_cierre_rango = (close - low) / rango_barra

    out = pd.DataFrame(
        {
            "tr": tr,
            "R_compresion": R_compresion,
            "A_atr": A_atr,
            "ratio_R_A": ratio_R_A,
            "pos_cierre_rango": pos_cierre_rango,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_compresion, n_atr, ratio_compresion, mult_expansion, objetivo_atr):
    ind = indicators(df, n_compresion, n_atr, ratio_compresion, mult_expansion, objetivo_atr)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    tr = ind["tr"].to_numpy()
    R = ind["R_compresion"].to_numpy()
    A = ind["A_atr"].to_numpy()
    pos_cierre = ind["pos_cierre_rango"].to_numpy()

    n = len(df)

    # R_prev / A_prev: la compresion se mide con datos hasta la barra ANTERIOR
    # ya cerrada, de forma que la propia barra de expansion (que agranda su
    # rango verdadero) no infla su propio umbral de referencia. Esa
    # autorreferencia era lo que hacia que la condicion de expansion casi
    # nunca se cumpliera junto con la de compresion.
    R_prev = np.empty(n)
    A_prev = np.empty(n)
    R_prev[:] = np.nan
    A_prev[:] = np.nan
    R_prev[1:] = R[:-1]
    A_prev[1:] = A[:-1]
    ratio_prev = R_prev / A_prev

    cond1_compresion_previa = ratio_prev < ratio_compresion
    cond2_expansion_actual = tr > (mult_expansion * R_prev)
    cond3_cierre_alcista = pos_cierre > (2.0 / 3.0)

    validos = ~(np.isnan(ratio_prev) | np.isnan(R_prev) | np.isnan(pos_cierre))
    raw_entry = validos & cond1_compresion_previa & cond2_expansion_actual & cond3_cierre_alcista

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Horizonte corto y fijo: la tesis es cobrar el primer tramo del impulso,
    # no dejarlo correr, asi que no se convierte en parametro libre.
    max_barras = 8

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_atr = A[i]
                target_price = close[i] + objetivo_atr * entry_atr
        else:
            bars_held = i - entry_idx
            objetivo_alcanzado = high[i] >= target_price
            expansion_invalidada = close[i] < entry_low
            tiempo_agotado = bars_held >= max_barras

            if objetivo_alcanzado or expansion_invalidada or tiempo_agotado:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                target_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits