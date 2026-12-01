import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 23, "int"),     # hora (reloj del índice) de la barra de entrada, tramo final de sesión
    "umbral_ret": (0.0005, 0.02, "float"),  # retorno acumulado mínimo desde la apertura de contado
    "mult_vol": (0.8, 3.0, "float"),     # múltiplo de volumen respecto a la media histórica en esa hora
    "vol_len": (5, 60, "int"),           # nº de ocurrencias previas (días) para la media de volumen por hora
    "max_hold": (1, 6, "int"),           # nº máximo de barras en la posición
}


def indicators(df, hora_entrada, umbral_ret, mult_vol, vol_len, max_hold):
    day = df.index.floor("D")
    hour = df.index.hour

    # Apertura de contado del día (primer open del día) y cierre de la barra anterior (misma jornada)
    open_dia = df.groupby(day)["open"].transform("first")
    close_prev = df.groupby(day)["close"].shift(1)
    ret_acum_prev = close_prev / open_dia - 1.0

    # Volumen de la barra anterior (misma jornada)
    vol_prev = df.groupby(day)["volume"].shift(1)

    # Media de volumen de las últimas `vol_len` ocurrencias de cada hora del día,
    # excluyendo la barra actual (shift(1) dentro del grupo por hora, sin freq -> nunca lanza NullFrequencyError)
    vol_avg_por_hora = df.groupby(hour)["volume"].transform(
        lambda s: s.shift(1).rolling(vol_len, min_periods=vol_len).mean()
    )
    # Trasladado a la barra anterior dentro de la misma jornada, para comparar contra su propia hora
    vol_avg_prev = vol_avg_por_hora.groupby(day).shift(1)

    vol_ratio = vol_prev / vol_avg_prev.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["hora"] = hour.astype(float)
    out["ret_acum_prev"] = ret_acum_prev
    out["vol_prev"] = vol_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, hora_entrada, umbral_ret, mult_vol, vol_len, max_hold):
    ind = indicators(df, hora_entrada, umbral_ret, mult_vol, vol_len, max_hold)
    day = df.index.floor("D")
    hour = df.index.hour

    cond_hora = hour == hora_entrada
    cond_ret = ind["ret_acum_prev"] > umbral_ret
    cond_vol = ind["vol_prev"] > (mult_vol * ind["vol_avg_prev"])

    entries = (cond_hora & cond_ret & cond_vol).fillna(False)
    entries = entries.astype(bool)

    # Última barra de cada sesión (hora máxima observada ese día, es estructura de calendario, no precio futuro)
    last_ts_por_dia = pd.Series(df.index, index=df.index).groupby(day).transform("max")
    exit_fin_sesion = pd.Series(df.index == last_ts_por_dia, index=df.index)

    # Salida por tiempo máximo en posición: desplazamiento puramente causal (posicional, sin freq)
    exit_por_tiempo = entries.shift(max_hold, fill_value=False)

    exits = (exit_fin_sesion | exit_por_tiempo).astype(bool)

    return entries, exits