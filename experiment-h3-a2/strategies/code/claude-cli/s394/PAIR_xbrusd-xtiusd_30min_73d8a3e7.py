import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_mediana": (10, 300, "int"),
    "umbral_entrada": (0.5, 4.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (4, 60, "int"),
}


def _zscore_robusto(df_a, df_b, ventana_mediana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    r = np.log(close_a) - np.log(close_b)

    # mediana y ATR del cociente calculados SOLO con datos hasta t-1
    # (shift(1) antes del rolling evita cualquier fuga de la barra actual)
    r_lag = r.shift(1)
    m = r_lag.rolling(window=ventana_mediana, min_periods=ventana_mediana).median()
    a = (
        r_lag.diff()
        .abs()
        .rolling(window=ventana_mediana, min_periods=ventana_mediana)
        .mean()
    )

    z = (r - m) / a.replace(0.0, np.nan)

    return r, m, a, z


def indicators(df_a, df_b, ventana_mediana, umbral_entrada, umbral_salida, hold_max):
    r, m, a, z = _zscore_robusto(df_a, df_b, ventana_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mediana_r"] = m
    out["atr_r"] = a
    out["z_robusto"] = z
    out["abs_z"] = z.abs()
    out["abs_z_prev"] = z.abs().shift(1)
    out["ampliando"] = out["abs_z"] > out["abs_z_prev"]
    return out


def generate_signals(df_a, df_b, ventana_mediana, umbral_entrada, umbral_salida, hold_max):
    r, m, a, z = _zscore_robusto(df_a, df_b, ventana_mediana)
    abs_z = z.abs()
    abs_z_prev = abs_z.shift(1)
    ampliando = abs_z > abs_z_prev

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    ampliando_vals = ampliando.to_numpy()

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ampl_i = ampliando_vals[i]

        if not np.isfinite(zi):
            continue

        if estado == 0:
            if zi < -umbral_entrada and ampl_i:
                entradas_largo[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada and ampl_i:
                entradas_corto[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if zi >= -umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if zi <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto