import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
    "umbral_ruptura": (3.0, 6.0, "float"),
}


def _zscore_spread(df_a, df_b, ventana):
    """
    df_a = xbrusd (Brent), df_b = xtiusd (WTI).
    r = log(brent) - log(wti). Todo el cálculo es causal:
    rolling estándar (no centrado), sin shift negativo ni estadísticos
    calculados sobre la serie completa.
    """
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    a_close = df_a["close"].reindex(idx)
    b_close = df_b["close"].reindex(idx)

    log_ratio = np.log(a_close) - np.log(b_close)

    media_movil = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion_movil = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    desviacion_valida = desviacion_movil.replace(0.0, np.nan)

    z = (log_ratio - media_movil) / desviacion_valida

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_movil": media_movil,
            "desviacion_movil": desviacion_movil,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_ruptura):
    out = _zscore_spread(df_a, df_b, ventana)
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_ruptura"] = umbral_ruptura
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_ruptura):
    calc = _zscore_spread(df_a, df_b, ventana)
    z = calc["z"]
    idx = z.index
    n = len(idx)

    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Estado: 0 = plano, 1 = largo el spread (largo A/xbrusd, corto B/xtiusd),
    # -1 = corto el spread (corto A/xbrusd, largo B/xtiusd)
    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]
        if math.isnan(zv):
            continue

        if posicion == 0:
            if zv <= -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zv >= umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            reversion = abs(zv) < umbral_salida
            ruptura = abs(zv) > umbral_ruptura
            tiempo_agotado = barras_en_posicion >= max_barras
            if reversion or ruptura or tiempo_agotado:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            reversion = abs(zv) < umbral_salida
            ruptura = abs(zv) > umbral_ruptura
            tiempo_agotado = barras_en_posicion >= max_barras
            if reversion or ruptura or tiempo_agotado:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto