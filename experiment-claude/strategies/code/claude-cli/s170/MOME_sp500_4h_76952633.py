import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 60, "int"),
    "umbral_entrada": (0.2, 1.5, "float"),
    "delta_histeresis": (0.1, 0.8, "float"),
    "factor_vol_stop": (1.5, 3.0, "float"),
}


def indicators(df, n_lookback, umbral_entrada, delta_histeresis, factor_vol_stop):
    close = df["close"]

    # Retornos logarítmicos de una barra, usados para estimar la volatilidad
    # realizada del propio plazo de lookback (solo con datos ya cerrados).
    ret_log = np.log(close / close.shift(1))

    # Retorno acumulado sobre el plazo intermedio.
    retorno_acumulado = close / close.shift(n_lookback) - 1.0

    # Volatilidad realizada por barra, escalada a la volatilidad ESPERADA
    # del retorno acumulado bajo un paseo aleatorio (sqrt(n) barras), de modo
    # que la señal quede en unidades comparables ("desviaciones" del propio
    # horizonte) en lugar de mezclar un retorno de n barras con una vol
    # anualizada en escalas muy distintas.
    vol_barra = ret_log.rolling(n_lookback).std()
    sigma_periodo = vol_barra * np.sqrt(float(n_lookback))

    senal = retorno_acumulado / sigma_periodo.replace(0.0, np.nan)
    senal = senal.replace([np.inf, -np.inf], np.nan)

    umbral_salida = umbral_entrada - delta_histeresis

    out = pd.DataFrame(index=df.index)
    out["retorno_acumulado"] = retorno_acumulado
    out["vol_realizada"] = vol_barra
    out["sigma_periodo"] = sigma_periodo
    out["senal"] = senal
    out["senal_prev"] = senal.shift(1)
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["factor_vol_stop"] = factor_vol_stop
    return out


def generate_signals(df, n_lookback, umbral_entrada, delta_histeresis, factor_vol_stop):
    ind = indicators(df, n_lookback, umbral_entrada, delta_histeresis, factor_vol_stop)

    senal_vals = ind["senal"].values
    senal_prev_vals = ind["senal_prev"].values
    vol_vals = ind["vol_realizada"].values

    umbral_salida = umbral_entrada - delta_histeresis

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    vol_entrada = np.nan

    for i in range(n):
        s = senal_vals[i]
        sp = senal_prev_vals[i]
        v = vol_vals[i]

        if np.isnan(s) or np.isnan(v):
            continue

        if not en_posicion:
            mejorando = (not np.isnan(sp)) and (s > sp)
            if (s > umbral_entrada) and mejorando:
                entradas.iloc[i] = True
                en_posicion = True
                vol_entrada = v
        else:
            perdida_pendiente = s < umbral_salida
            explosion_vol = (not np.isnan(vol_entrada)) and (v > factor_vol_stop * vol_entrada)
            if perdida_pendiente or explosion_vol:
                salidas.iloc[i] = True
                en_posicion = False
                vol_entrada = np.nan

    return entradas, salidas