import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.3, 0.9, "float"),
    "caida_max": (0.005, 0.05, "float"),
    "hora_cierre": (10, 23, "int"),
    "hora_salida": (5, 20, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, pos_cierre, caida_max, hora_cierre, hora_salida, hold_max):
    # Clave de sesion (dia calendario de cada barra)
    day_key = df.index.floor("D")

    # Extremos y apertura de la sesion, calculados de forma expandida
    # (solo con barras pasadas y la actual dentro del mismo dia) para no
    # usar informacion futura.
    day_open = df.groupby(day_key)["open"].transform("first")
    day_high_cum = df.groupby(day_key)["high"].cummax()
    day_low_cum = df.groupby(day_key)["low"].cummin()

    rango = day_high_cum - day_low_cum
    rango_seguro = rango.where(rango > 0)

    pos_en_rango = (df["close"] - day_low_cum) / rango_seguro
    retorno_dia = df["close"] / day_open - 1.0

    horas = pd.Series(df.index.hour, index=df.index)
    es_barra_cierre = (horas == hora_cierre).astype(int)
    es_barra_salida = (horas == hora_salida).astype(int)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["day_high_cum"] = day_high_cum
    out["day_low_cum"] = day_low_cum
    out["rango_sesion"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["retorno_dia"] = retorno_dia
    out["es_barra_cierre"] = es_barra_cierre
    out["es_barra_salida"] = es_barra_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df, pos_cierre, caida_max, hora_cierre, hora_salida, hold_max):
    ind = indicators(df, pos_cierre, caida_max, hora_cierre, hora_salida, hold_max)

    es_barra_cierre = ind["es_barra_cierre"].astype(bool)
    pos_en_rango = ind["pos_en_rango"]
    retorno_dia = ind["retorno_dia"]

    condicion_no_liquidacion = pos_en_rango > pos_cierre
    condicion_no_caida_fuerte = retorno_dia > -caida_max

    entries = es_barra_cierre & condicion_no_liquidacion & condicion_no_caida_fuerte
    entries = entries.fillna(False).astype(bool)

    es_barra_salida = ind["es_barra_salida"].astype(bool)

    # Id incremental de "ciclo" de posicion: se incrementa en cada entrada.
    entry_id = entries.cumsum()
    hay_entrada_previa = entry_id > 0

    # Barras transcurridas desde la ultima entrada (0 en la propia barra
    # de entrada, 1 en la siguiente, etc.), calculado solo hacia atras.
    barras_desde_entrada = df.groupby(entry_id).cumcount()
    barras_desde_entrada = pd.Series(barras_desde_entrada, index=df.index)

    salida_forzosa = hay_entrada_previa & (barras_desde_entrada >= hold_max)

    exits = (es_barra_salida | salida_forzosa) & hay_entrada_previa
    exits = exits.fillna(False).astype(bool)

    return entries, exits