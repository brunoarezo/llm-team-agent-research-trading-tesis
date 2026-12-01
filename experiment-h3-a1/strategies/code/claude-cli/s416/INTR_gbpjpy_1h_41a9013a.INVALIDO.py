import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_ruptura": (0.0, 0.5, "float"),
    "ratio_rango": (0.4, 1.5, "float"),
    "vent_atr": (20, 220, "int"),
    "hora_limite": (9, 15, "int"),
    "hold_max": (3, 10, "int"),
}


def _sesion_asiatica_cierre(df, hora_fin_asia=7):
    horas = df.index.hour
    dias = df.index.normalize()

    es_asia = horas <= hora_fin_asia

    tmp = pd.DataFrame({
        "dia": dias,
        "es_asia": es_asia,
        "high": df["high"].values,
        "low": df["low"].values,
    }, index=df.index)

    asia = tmp[tmp["es_asia"]]
    max_asia_por_dia = asia.groupby("dia")["high"].max()
    min_asia_por_dia = asia.groupby("dia")["low"].min()

    max_asia = dias.map(max_asia_por_dia).astype(float)
    min_asia = dias.map(min_asia_por_dia).astype(float)
    max_asia = pd.Series(max_asia, index=df.index)
    min_asia = pd.Series(min_asia, index=df.index)

    return max_asia, min_asia


def _atr(df, vent_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=vent_atr, min_periods=vent_atr).mean()
    return atr


def indicators(df, k_ruptura, ratio_rango, vent_atr, hora_limite, hold_max):
    max_asia, min_asia = _sesion_asiatica_cierre(df, hora_fin_asia=7)
    amplitud_asia = max_asia - min_asia
    atr = _atr(df, vent_atr)

    umbral_ruptura = max_asia + k_ruptura * amplitud_asia
    ratio_amplitud_atr = amplitud_asia / atr

    out = pd.DataFrame({
        "max_asia": max_asia,
        "min_asia": min_asia,
        "amplitud_asia": amplitud_asia,
        "atr": atr,
        "ratio_amplitud_atr": ratio_amplitud_atr,
        "umbral_ruptura": umbral_ruptura,
        "close": df["close"],
    }, index=df.index)

    return out


def generate_signals(df, k_ruptura, ratio_rango, vent_atr, hora_limite, hold_max):
    ind = indicators(df, k_ruptura, ratio_rango, vent_atr, hora_limite, hold_max)

    horas = df.index.hour
    dias = df.index.normalize()

    en_ventana_entrada = (horas >= 8) & (horas <= hora_limite)
    rango_comprimido = ind["amplitud_asia"] < (ratio_rango * ind["atr"])
    rompe_umbral = df["close"] > ind["umbral_ruptura"]
    datos_validos = ind["max_asia"].notna() & ind["atr"].notna() & ind["amplitud_asia"].notna()

    condicion_entrada_bruta = en_ventana_entrada & rango_comprimido & rompe_umbral & datos_validos

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    tmp = pd.DataFrame({
        "dia": dias,
        "cond": condicion_entrada_bruta,
    }, index=df.index)

    ya_entro_hoy = tmp.groupby("dia")["cond"].cumsum()
    primera_ruptura_dia = condicion_entrada_bruta & (ya_entro_hoy == 1)

    entradas = primera_ruptura_dia.copy()

    n = len(df)
    idx_arr = df.index
    close_arr = df["close"].values
    max_asia_arr = ind["max_asia"].values
    horas_arr = horas.values
    dias_arr = dias.values

    en_posicion = False
    dia_entrada = None
    max_asia_entrada = None
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            cambio_de_dia = dias_arr[i] != dia_entrada
            ruptura_falsa = close_arr[i] < max_asia_entrada
            fin_sesion = horas_arr[i] >= 16
            tiempo_agotado = barras_transcurridas >= hold_max

            if cambio_de_dia or ruptura_falsa or fin_sesion or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                dia_entrada = None
                max_asia_entrada = None
                barra_entrada = -1

        if (not en_posicion) and entradas.iloc[i]:
            en_posicion = True
            dia_entrada = dias_arr[i]
            max_asia_entrada = max_asia_arr[i]
            barra_entrada = i

    if en_posicion and n > 0:
        salidas.iloc[n - 1] = True

    return entradas, salidas