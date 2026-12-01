import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (18, 23, "int"),
    "hora_fin": (3, 9, "int"),
    "n_act": (10, 60, "int"),
    "mult_act": (0.4, 1.3, "float"),
    "despl_max_pips": (2.0, 40.0, "float"),
}


def _en_ventana(hour_series, hora_ini, hora_fin):
    # Ventana nocturna, puede cruzar medianoche (hora_ini > hora_fin).
    if hora_ini < hora_fin:
        return (hour_series >= hora_ini) & (hour_series < hora_fin)
    else:
        return (hour_series >= hora_ini) | (hour_series < hora_fin)


def indicators(df, hora_ini, hora_fin, n_act, mult_act, despl_max_pips):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]
    hour = df.index.hour

    en_ventana = _en_ventana(hour, hora_ini, hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    # Mediana móvil de actividad calculada SOLO con barras ya cerradas
    # anteriores a la actual (shift(1) evita que la propia barra de
    # entrada contamine su umbral).
    min_p = max(2, n_act // 2)
    vol_mediana = volume.rolling(n_act, min_periods=min_p).median().shift(1)

    # Marca la primera barra de cada instancia de ventana (transición
    # False -> True). El primer dato de la serie también cuenta como
    # marca si ya arranca dentro de ventana.
    en_ventana_prev = en_ventana.shift(1, fill_value=False)
    marker = en_ventana & (~en_ventana_prev)

    # Identificador de instancia de ventana (se incrementa en cada marca).
    group_id = marker.cumsum()

    # Precio de referencia: cierre de la barra que abrió la ventana,
    # propagado hacia adelante (ffill usa solo valores pasados, no futuros).
    window_start_close = close.where(marker).ffill()

    # Máximo alcanzado dentro de la ventana ANTES de la barra actual
    # (cummax por grupo y luego shift(1) dentro del mismo grupo).
    high_en_ventana = high.where(en_ventana)
    cummax_ventana = high_en_ventana.groupby(group_id).cummax()
    maximo_previo = cummax_ventana.groupby(group_id).shift(1)

    pip = 0.0001
    despl_max = despl_max_pips * pip
    distancia_retroceso = window_start_close - close

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["en_ventana"] = en_ventana.astype(int)
    out["vol_mediana_shift"] = vol_mediana
    out["window_start_close"] = window_start_close
    out["distancia_retroceso"] = distancia_retroceso
    out["maximo_previo_ventana"] = maximo_previo
    out["umbral_actividad"] = mult_act * vol_mediana
    out["despl_max"] = despl_max
    return out


def generate_signals(df, hora_ini, hora_fin, n_act, mult_act, despl_max_pips):
    ind = indicators(df, hora_ini, hora_fin, n_act, mult_act, despl_max_pips)
    close = df["close"]
    volume = df["volume"]

    en_ventana = ind["en_ventana"].astype(bool)
    vol_mediana = ind["vol_mediana_shift"]
    window_start_close = ind["window_start_close"]
    maximo_previo = ind["maximo_previo_ventana"]
    despl_max = despl_max_pips * 0.0001

    baja_actividad = volume < (mult_act * vol_mediana)
    retroceso = close < window_start_close
    dentro_desplazamiento = (window_start_close - close) < despl_max

    entries = (
        en_ventana
        & baja_actividad
        & retroceso
        & dentro_desplazamiento
        & vol_mediana.notna()
        & window_start_close.notna()
    )

    # Salida por reloj: primera barra que queda fuera de la ventana tras
    # haber estado dentro (apertura europea).
    en_ventana_prev = en_ventana.shift(1, fill_value=False)
    salida_reloj = (~en_ventana) & en_ventana_prev

    # Salida por objetivo de precio: el cierre supera el máximo previo
    # de la ventana muerta, mientras seguimos dentro de la ventana.
    salida_objetivo = en_ventana & (close > maximo_previo) & maximo_previo.notna()

    exits = salida_reloj | salida_objetivo

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits