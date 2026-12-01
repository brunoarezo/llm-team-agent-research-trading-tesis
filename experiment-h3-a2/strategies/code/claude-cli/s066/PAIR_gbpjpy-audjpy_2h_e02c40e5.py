import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "atr_mult_min": (0.2, 2.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, atr_mult_min, hold_max):
    s = _spread(df_a, df_b)

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.replace(0, np.nan)
    z = (s - media) / desv_segura

    # ATR del spread sintético, construido a partir de los ATR de cada pata
    # (aproximación conservadora del rango del spread combinando ambos rangos).
    tr_a = _true_range(df_a) / df_a["close"]
    tr_b = _true_range(df_b) / df_b["close"]
    tr_spread = tr_a + tr_b
    atr = tr_spread.rolling(ventana, min_periods=ventana).mean()

    ret_abs = s.diff().abs()

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    out["atr"] = atr
    out["ret_abs"] = ret_abs
    out["ret_atr_ratio"] = ret_abs / atr.replace(0, np.nan)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, atr_mult_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, atr_mult_min, hold_max)
    z = ind["z"]
    ratio = ind["ret_atr_ratio"]

    valido = z.notna() & ratio.notna()

    filtro_movimiento = ratio >= atr_mult_min

    entradas_largo = valido & filtro_movimiento & (z < -umbral_z)
    entradas_corto = valido & filtro_movimiento & (z > umbral_z)

    # Asegurar exclusividad estricta entre entradas
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_por_cero = valido & (z.abs() < umbral_salida)

    # Conteo de barras en posición para aplicar hold_max, simulando el estado
    # posición-a-posición sin usar información futura.
    n = len(z)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo_final = np.zeros(n, dtype=bool)
    ent_corto_final = np.zeros(n, dtype=bool)

    idx_el = entradas_largo.to_numpy()
    idx_ec = entradas_corto.to_numpy()
    idx_sc = salidas_por_cero.to_numpy()

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if idx_sc[i] or barras_en_pos >= hold_max:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if idx_sc[i] or barras_en_pos >= hold_max:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if idx_el[i]:
                en_largo = True
                ent_largo_final[i] = True
                barras_en_pos = 0
            elif idx_ec[i]:
                en_corto = True
                ent_corto_final[i] = True
                barras_en_pos = 0

    entradas_largo_out = pd.Series(ent_largo_final, index=z.index)
    entradas_corto_out = pd.Series(ent_corto_final, index=z.index)
    salidas_largo_out = pd.Series(sal_largo, index=z.index)
    salidas_corto_out = pd.Series(sal_corto, index=z.index)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out