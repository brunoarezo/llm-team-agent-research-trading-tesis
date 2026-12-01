import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    media_prev = media.shift(1)
    desv_prev = desv.shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - media_prev) / desv_prev.replace(0.0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, vol_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    # Volatilidad realizada del spread (variacion barra a barra), en regimen
    # normal si no supera vol_max veces su mediana reciente. Todo calculado
    # con datos hasta la barra previa (shift(1)) para evitar look-ahead.
    n_vol = max(5, ventana // 4)
    n_mediana = max(n_vol * 3, ventana)

    spread_diff = spread.diff().abs()
    vol_realizada = spread_diff.rolling(window=n_vol, min_periods=n_vol).mean()
    vol_mediana = vol_realizada.rolling(window=n_mediana, min_periods=n_mediana).median()

    vol_realizada_prev = vol_realizada.shift(1)
    vol_mediana_prev = vol_mediana.shift(1)

    ratio_vol = vol_realizada_prev / vol_mediana_prev.replace(0.0, np.nan)
    regimen_normal = ratio_vol <= vol_max

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["vol_realizada"] = vol_realizada
    df["vol_mediana"] = vol_mediana
    df["ratio_vol"] = ratio_vol
    df["regimen_normal"] = regimen_normal
    df["umbral_entrada"] = umbral_entrada
    df["umbral_salida"] = umbral_salida
    df["umbral_stop"] = umbral_stop

    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, vol_max)

    z = ind["z"]
    regimen_normal = ind["regimen_normal"].fillna(False)

    z_valido = z.notna()

    # Spread barato -> largo el spread (comprar A=xau, vender B=xag)
    entradas_largo = z_valido & regimen_normal & (z < -umbral_entrada)

    # Spread caro -> corto el spread (vender A=xau, comprar B=xag)
    entradas_corto = z_valido & regimen_normal & (z > umbral_entrada)

    # Salidas por reversion a la media
    salidas_por_reversion = z_valido & (z.abs() < umbral_salida)

    # Salidas por stop estructural: en largo el spread se rompe hacia abajo
    # (z aun mas negativo que -umbral_stop); en corto el spread se rompe
    # hacia arriba (z aun mas positivo que +umbral_stop).
    stop_largo = z_valido & (z < -umbral_stop)
    stop_corto = z_valido & (z > umbral_stop)

    salidas_largo = salidas_por_reversion | stop_largo
    salidas_corto = salidas_por_reversion | stop_corto

    # Garantiza exclusividad estricta entre entradas de largo y corto
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto