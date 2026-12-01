import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # lookback para media/desv. del log-ratio (z-score)
    "umbral_z": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estándar
    "atr_n": (5, 30, "int"),          # lookback del ATR normalizado de cada pata
    "ratio_rango": (1.0, 3.0, "float"),  # asimetría mínima entre los rangos normalizados de las dos patas
    "hold_max": (5, 60, "int"),       # barras máximas en la posición antes de forzar salida
}


def _atr_normalizado(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr / df["close"]


def indicators(df_a, df_b, ventana, umbral_z, atr_n, ratio_rango, hold_max):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()
    desv_segura = desv.replace(0.0, np.nan)
    z = (log_ratio - media) / desv_segura

    atr_norm_a = _atr_normalizado(df_a, atr_n)
    atr_norm_b = _atr_normalizado(df_b, atr_n)

    mayor = np.maximum(atr_norm_a, atr_norm_b)
    menor = np.minimum(atr_norm_a, atr_norm_b).replace(0.0, np.nan)
    rango_ratio = mayor / menor

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_norm_a"] = atr_norm_a
    out["atr_norm_b"] = atr_norm_b
    out["rango_ratio"] = rango_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, atr_n, ratio_rango, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, atr_n, ratio_rango, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)
    rango_ratio = ind["rango_ratio"]

    cond_asimetria = (rango_ratio > ratio_rango).fillna(False)

    # Entradas: spread barato -> largo spread; spread caro -> corto spread.
    # z_entrada > 0 evita que ambas condiciones se solapen jamás en la misma barra.
    entradas_largo = ((z < -umbral_z) & cond_asimetria).fillna(False)
    entradas_corto = ((z > umbral_z) & cond_asimetria).fillna(False)

    # Salidas por reversión: el z-score cruza el cero.
    cruce_arriba = ((z_prev < 0) & (z >= 0)).fillna(False)
    cruce_abajo = ((z_prev > 0) & (z <= 0)).fillna(False)

    # Salidas por tiempo: barras transcurridas desde la última entrada de cada lado.
    grupo_largo = entradas_largo.cumsum()
    barras_desde_largo = df_a.groupby(grupo_largo).cumcount()
    salida_tiempo_largo = (grupo_largo > 0) & (barras_desde_largo >= hold_max)

    grupo_corto = entradas_corto.cumsum()
    barras_desde_corto = df_a.groupby(grupo_corto).cumcount()
    salida_tiempo_corto = (grupo_corto > 0) & (barras_desde_corto >= hold_max)

    salidas_largo = (cruce_arriba | salida_tiempo_largo).fillna(False)
    salidas_corto = (cruce_abajo | salida_tiempo_corto).fillna(False)

    # Exclusividad estricta entre las cuatro series en la misma barra,
    # con prioridad: entrada larga > entrada corta > salida larga > salida corta.
    entradas_largo = entradas_largo.astype(bool)
    entradas_corto = (entradas_corto & ~entradas_largo).astype(bool)
    salidas_largo = (salidas_largo & ~entradas_largo & ~entradas_corto).astype(bool)
    salidas_corto = (salidas_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto