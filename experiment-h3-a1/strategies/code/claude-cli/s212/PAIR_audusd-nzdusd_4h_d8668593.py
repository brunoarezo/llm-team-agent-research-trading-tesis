import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_amplitud": (20, 200, "int"),
    "hold_max": (5, 60, "int"),
}


def _compute_core(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_amplitud):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv.replace(0, np.nan)

    # dispersion reciente del ratio: desviacion tipica rolling sobre ventana_amplitud
    dispersion = r.rolling(window=ventana_amplitud, min_periods=ventana_amplitud).std()
    # mediana historica de esa dispersion, usando solo datos pasados (expanding, sin lookahead)
    dispersion_mediana = dispersion.expanding(min_periods=ventana_amplitud).median()

    amplitud_suficiente = dispersion > dispersion_mediana

    return r, media, desv, z, dispersion, dispersion_mediana, amplitud_suficiente


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_amplitud, hold_max):
    r, media, desv, z, dispersion, dispersion_mediana, amplitud_suficiente = _compute_core(
        df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_amplitud
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["z_score"] = z
    out["dispersion_reciente"] = dispersion
    out["dispersion_mediana_historica"] = dispersion_mediana
    out["amplitud_suficiente"] = amplitud_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_amplitud, hold_max):
    r, media, desv, z, dispersion, dispersion_mediana, amplitud_suficiente = _compute_core(
        df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_amplitud
    )

    z_valid = z.notna()

    # Condiciones de entrada crudas
    entrada_largo_cruda = (z < -umbral_entrada) & amplitud_suficiente & z_valid
    entrada_corto_cruda = (z > umbral_entrada) & amplitud_suficiente & z_valid

    n = len(df_a.index)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    entrada_largo_vals = entrada_largo_cruda.values
    entrada_corto_vals = entrada_corto_cruda.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        z_ok = not (isinstance(zi, float) and math.isnan(zi))

        if posicion == 0:
            if entrada_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir_por_reversion = z_ok and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_por_reversion = z_ok and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto