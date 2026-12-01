import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sma": (5, 30, "int"),
    "n_ret": (3, 20, "int"),
    "hold_bars": (2, 20, "int"),
    "dia_ini": (0, 4, "int"),
    "dia_fin": (0, 4, "int"),
}


def indicators(df, n_sma, n_ret, hold_bars, dia_ini, dia_fin):
    close = df["close"]

    sma = close.rolling(window=n_sma, min_periods=n_sma).mean()

    log_ret = np.log(close / close.shift(1))
    cum_ret = log_ret.rolling(window=n_ret, min_periods=n_ret).sum()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "cum_ret": cum_ret,
            "weekday": weekday,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sma, n_ret, hold_bars, dia_ini, dia_fin):
    close = df["close"]

    sma = close.rolling(window=n_sma, min_periods=n_sma).mean()
    log_ret = np.log(close / close.shift(1))
    cum_ret = log_ret.rolling(window=n_ret, min_periods=n_ret).sum()
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    dia_lo = min(dia_ini, dia_fin)
    dia_hi = max(dia_ini, dia_fin)
    en_dias_objetivo = weekday.between(dia_lo, dia_hi)

    # Todo lo usado en la entrada se referencia sobre la barra PREVIA ya cerrada.
    close_prev = close.shift(1)
    sma_prev = sma.shift(1)
    cum_ret_prev = cum_ret.shift(1)

    debilidad_previa = close_prev < sma_prev
    momentum_negativo = cum_ret_prev < 0

    candidato_entrada = (
        en_dias_objetivo & debilidad_previa & momentum_negativo
    ).fillna(False)

    # Condicion de recuperacion evaluada con datos de la barra actual (ya cerrada).
    recuperacion = (close > sma).fillna(False)

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    candidato_vals = candidato_entrada.values
    recuperacion_vals = recuperacion.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if candidato_vals[i]:
                entradas[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if recuperacion_vals[i] or barras_en_posicion >= hold_bars:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits