import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hora_salida": (4, 14, "int"),
    "lookback": (20, 400, "int"),
    "z_entrada": (0.3, 2.5, "float"),
}


def _spread_zscore(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    sigma = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - media) / sigma
    return spread, media, sigma, z


def indicators(df_a, df_b, hora_entrada, hora_salida, lookback, z_entrada):
    spread, media, sigma, z = _spread_zscore(df_a, df_b, lookback)

    vol_realizada = spread.diff().rolling(lookback, min_periods=lookback).std()
    vol_mediana = vol_realizada.rolling(lookback, min_periods=lookback).median()

    horas = df_a.index.hour
    es_dia_habil = df_a.index.weekday < 5

    ventana_asia = pd.Series(
        (horas >= hora_entrada) & (horas < (hora_entrada + 1) % 24),
        index=df_a.index,
    )
    if hora_entrada == 23:
        ventana_asia = pd.Series(horas == 23, index=df_a.index)

    ventana_salida = pd.Series(horas >= hora_salida, index=df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["ventana_asia"] = ventana_asia
    out["ventana_salida"] = ventana_salida
    out["es_dia_habil"] = es_dia_habil
    return out


def generate_signals(df_a, df_b, hora_entrada, hora_salida, lookback, z_entrada):
    ind = indicators(df_a, df_b, hora_entrada, hora_salida, lookback, z_entrada)

    z = ind["z"]
    vol_ok = ind["vol_realizada"] > ind["vol_mediana"]
    condicion_base = (
        ind["ventana_asia"]
        & ind["es_dia_habil"]
        & vol_ok
        & z.notna()
        & ind["vol_mediana"].notna()
    )

    entradas_largo = condicion_base & (z < -z_entrada)
    entradas_corto = condicion_base & (z > z_entrada)

    # Salida por apertura europea/Londres o por reversión del z-score a 0
    cruce_a_cero = (z.shift(1) < 0) & (z >= 0)
    cruce_a_cero_desde_arriba = (z.shift(1) > 0) & (z <= 0)

    salidas_largo = ind["ventana_salida"] | cruce_a_cero
    salidas_corto = ind["ventana_salida"] | cruce_a_cero_desde_arriba

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Garantizar exclusividad entre entradas largo/corto en la misma barra
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto