import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_exp": (1.0, 1.6, "float"),
    "buf_atr": (0.05, 0.5, "float"),
    "n_tech": (4, 20, "int"),
    "hold_max": (6, 30, "int"),
}


def indicators(df, k_exp, buf_atr, n_tech, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Techo: máximo de high sobre las n_tech barras cerradas ESTRICTAMENTE
    # anteriores a t (t-n_tech .. t-1), sin incluir la barra actual.
    techo = high.rolling(window=n_tech, min_periods=n_tech).max().shift(1)

    # Varianza corta y larga sobre log-retornos, ventanas constantes.
    log_ret = np.log(close / close.shift(1))
    rv_corto = log_ret.rolling(window=20, min_periods=20).std()
    rv_largo = log_ret.rolling(window=80, min_periods=80).std()
    rv_ratio = rv_corto / rv_largo.replace(0.0, np.nan)

    # ATR14 tomado en t-1 (no incluye la barra actual).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()
    atr14_prev = atr14.shift(1)

    nivel_ruptura = techo + buf_atr * atr14_prev

    # SMA de 12 cierres, ventana constante (no parámetro).
    sma12 = close.rolling(window=12, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["techo"] = techo
    out["atr14_prev"] = atr14_prev
    out["nivel_ruptura"] = nivel_ruptura
    out["rv_corto"] = rv_corto
    out["rv_largo"] = rv_largo
    out["rv_ratio"] = rv_ratio
    out["sma12"] = sma12
    out["k_exp_umbral"] = k_exp
    out["hold_max_barras"] = hold_max
    return out


def generate_signals(df, k_exp, buf_atr, n_tech, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k_exp, buf_atr, n_tech, hold_max)
    nivel_ruptura = ind["nivel_ruptura"]
    rv_ratio = ind["rv_ratio"]
    sma12 = ind["sma12"]

    cond_ruptura = close > nivel_ruptura
    cond_varianza = rv_ratio >= k_exp
    señal_entrada_cruda = (cond_ruptura & cond_varianza).fillna(False)

    cond_salida_media = (close < sma12).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    cruda = señal_entrada_cruda.to_numpy()
    salida_media = cond_salida_media.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            salida_por_media = bool(salida_media[i])
            salida_por_tiempo = bars_held >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if bool(cruda[i]):
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits