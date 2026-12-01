import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "k_atr": (1.2, 3.0, "float"),
    "cierre_bajo": (0.2, 0.45, "float"),
    "n_tendencia": (100, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, k_atr, cierre_bajo, n_tendencia, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    rango = df["high"] - df["low"]
    rango_safe = rango.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_safe

    sma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["rango_barra"] = rango
    out["pos_cierre_rango"] = pos_cierre
    out["sma_tendencia"] = sma_tendencia
    out["capitulacion_umbral"] = k_atr * atr
    return out


def generate_signals(df, n_atr, k_atr, cierre_bajo, n_tendencia, hold_max):
    ind = indicators(df, n_atr, k_atr, cierre_bajo, n_tendencia, hold_max)

    tr_prev = ind["true_range"].shift(1)
    atr_hasta_2 = ind["atr"].shift(2)
    umbral_prev = k_atr * atr_hasta_2

    pos_cierre_prev = ind["pos_cierre_rango"].shift(1)
    high_prev = df["high"].shift(1)
    close_actual = df["close"]
    sma_tendencia_actual = ind["sma_tendencia"]

    cond_a = tr_prev > umbral_prev
    cond_b = pos_cierre_prev < cierre_bajo
    cond_c = close_actual > sma_tendencia_actual

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_capitulacion = np.full(n, np.nan)
    en_posicion = False
    barra_entrada = -1
    high_objetivo = np.nan

    entries_arr = entries.to_numpy()
    high_prev_arr = high_prev.to_numpy()
    close_arr = close_actual.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            if close_arr[i] > high_objetivo or barras_transcurridas >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                high_objetivo = np.nan

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barra_entrada = i
            high_objetivo = high_prev_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits