import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (20, 80, "int"),
    "margen_atr": (0.05, 1.0, "float"),
    "stop_atr": (0.1, 1.5, "float"),
    "tendencia_n": (20, 200, "int"),
    "hora_fin_rango": (5, 11, "int"),
}


def _sesion_horas(idx):
    return idx.hour + idx.minute / 60.0


def indicators(df, atr_n, margen_atr, stop_atr, tendencia_n, hora_fin_rango):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    hora_ini_rango = 0
    horas = _sesion_horas(df.index)
    fecha = df.index.normalize()

    en_rango = (horas >= hora_ini_rango) & (horas < hora_fin_rango)

    high_rango_masked = high.where(en_rango)
    low_rango_masked = low.where(en_rango)

    grp = fecha
    # máximo/mínimo acumulado del rango nocturno dentro de cada día, disponible
    # solo una vez cerrada cada barra (sin mirar al futuro)
    rango_max = high_rango_masked.groupby(grp).cummax()
    rango_min = low_rango_masked.groupby(grp).cummin()

    # propagar el último valor del rango una vez terminada la ventana nocturna
    rango_max_final = rango_max.groupby(grp).ffill()
    rango_min_final = rango_min.groupby(grp).ffill()

    umbral_entrada = rango_max_final + margen_atr * atr
    umbral_stop = rango_max_final - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_tendencia"] = sma_tendencia
    out["rango_max"] = rango_max_final
    out["rango_min"] = rango_min_final
    out["umbral_entrada"] = umbral_entrada
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df, atr_n, margen_atr, stop_atr, tendencia_n, hora_fin_rango):
    ind = indicators(df, atr_n, margen_atr, stop_atr, tendencia_n, hora_fin_rango)
    close = df["close"]

    hora_limite = 13
    hora_salida = 21

    horas = _sesion_horas(df.index)
    fecha = df.index.normalize()

    ventana_entrada = (horas >= hora_fin_rango) & (horas < hora_limite)
    es_hora_salida = horas >= hora_salida

    rango_valido = ind["rango_max"].notna() & ind["sma_tendencia"].notna() & ind["atr"].notna()

    condicion_ruptura = (
        ventana_entrada
        & rango_valido
        & (close > ind["umbral_entrada"])
        & (close > ind["sma_tendencia"])
    )

    # una sola entrada por día: solo la primera barra del día que cumple la condición
    grp = fecha
    orden_en_dia = condicion_ruptura.groupby(grp).cumsum()
    entradas = condicion_ruptura & (orden_en_dia == 1)

    salida_por_stop = rango_valido & (close < ind["umbral_stop"])
    salida_por_hora = es_hora_salida

    salidas = salida_por_stop | salida_por_hora

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas