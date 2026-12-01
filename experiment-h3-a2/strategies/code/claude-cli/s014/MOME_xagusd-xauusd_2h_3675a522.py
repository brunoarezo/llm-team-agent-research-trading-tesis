import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (6, 60, "int"),        # barras de 2h para el retorno del spread (~12h a 5 dias)
    "vol_window": (10, 100, "int"),    # barras para la desviacion tipica del retorno del spread
    "umbral_z": (0.5, 3.0, "float"),   # umbral en desviaciones tipicas del retorno del spread
    "max_hold": (5, 100, "int"),       # barras maximas en posicion
}


def indicators(df_a, df_b, lookback, vol_window, umbral_z, max_hold):
    # df_a = xagusd, df_b = xauusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    # retorno del spread sobre las ultimas 'lookback' barras cerradas
    spread_ret = spread - spread.shift(lookback)

    # desviacion tipica trailing del retorno del spread (sin usar datos futuros)
    vol_std = spread_ret.rolling(window=vol_window, min_periods=vol_window).std()

    momentum_z = spread_ret / vol_std

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_ret": spread_ret,
            "vol_std": vol_std,
            "momentum_z": momentum_z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, vol_window, umbral_z, max_hold):
    ind = indicators(df_a, df_b, lookback, vol_window, umbral_z, max_hold)
    spread_ret = ind["spread_ret"]
    vol_std = ind["vol_std"]

    threshold = umbral_z * vol_std
    vol_valida = vol_std.notna() & (vol_std > 0)

    # entrada largo spread: momentum positivo, retorno del spread rompe al alza
    entradas_largo = ((spread_ret > threshold) & vol_valida).fillna(False)
    # entrada corto spread: momentum negativo, retorno del spread rompe a la baja
    entradas_corto = ((spread_ret < -threshold) & vol_valida).fillna(False)

    # cruce de cero del retorno del spread (barra cerrada, sin usar futuro)
    prev_ret = spread_ret.shift(1)
    cross_down = ((prev_ret >= 0) & (spread_ret < 0)).fillna(False)
    cross_up = ((prev_ret <= 0) & (spread_ret > 0)).fillna(False)

    n = len(df_a.index)
    posiciones = np.arange(n)

    # barras transcurridas desde la ultima entrada en largo, vectorizado con ffill
    marca_largo = pd.Series(
        np.where(entradas_largo.values, posiciones, np.nan), index=df_a.index
    ).ffill()
    barras_desde_largo = posiciones - marca_largo.values
    salida_tiempo_largo = pd.Series(
        barras_desde_largo == max_hold, index=df_a.index
    ) & marca_largo.notna()

    # barras transcurridas desde la ultima entrada en corto
    marca_corto = pd.Series(
        np.where(entradas_corto.values, posiciones, np.nan), index=df_a.index
    ).ffill()
    barras_desde_corto = posiciones - marca_corto.values
    salida_tiempo_corto = pd.Series(
        barras_desde_corto == max_hold, index=df_a.index
    ) & marca_corto.notna()

    salidas_largo = (cross_down | salida_tiempo_largo).fillna(False)
    salidas_corto = (cross_up | salida_tiempo_corto).fillna(False)

    # exclusividad estricta entre las cuatro series
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto
    colision_salidas = salidas_largo & salidas_corto
    salidas_corto = salidas_corto & ~colision_salidas

    return (
        entradas_largo.astype(bool),
        salidas_largo.astype(bool),
        entradas_corto.astype(bool),
        salidas_corto.astype(bool),
    )