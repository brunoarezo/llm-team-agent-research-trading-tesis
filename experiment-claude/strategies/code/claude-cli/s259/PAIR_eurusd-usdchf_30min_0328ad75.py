import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_amplitud": (40, 400, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _log_spread(df_a, df_b):
    return np.log(df_a["close"]) + np.log(df_b["close"])


def indicators(df_a, df_b, ventana, ventana_amplitud, umbral_z_entrada, umbral_z_salida, hold_max):
    s = _log_spread(df_a, df_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv.replace(0.0, np.nan)

    ventana_mediana = max(ventana_amplitud, ventana)
    mediana_desv = desv.rolling(window=ventana_mediana, min_periods=ventana_mediana).median()
    amplitud_suficiente = desv > mediana_desv

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["amplitud_suficiente"] = amplitud_suficiente
    return out


def generate_signals(df_a, df_b, ventana, ventana_amplitud, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_amplitud, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z"]
    amplitud_suficiente = ind["amplitud_suficiente"].fillna(False)

    valido = z.notna()

    entradas_largo = valido & amplitud_suficiente & (z < -umbral_z_entrada)
    entradas_corto = valido & amplitud_suficiente & (z > umbral_z_entrada)

    n = len(z)
    idx = z.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    entradas_largo_vals = entradas_largo.to_numpy()
    entradas_corto_vals = entradas_corto.to_numpy()

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if np.isnan(zi):
                sale = barras_en_pos >= hold_max
            else:
                sale = (zi > -umbral_z_salida) or (barras_en_pos >= hold_max)
            if sale:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if np.isnan(zi):
                sale = barras_en_pos >= hold_max
            else:
                sale = (zi < umbral_z_salida) or (barras_en_pos >= hold_max)
            if sale:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0

    # Solo se permiten entradas cuando estamos planos (sin posicion previa en la misma barra)
    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)

    posicion = 0
    barras_en_pos = 0
    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if entradas_largo_vals[i]:
                entradas_largo_final.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
                continue
            elif entradas_corto_vals[i]:
                entradas_corto_final.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
                continue
        else:
            barras_en_pos += 1
            if posicion == 1:
                if np.isnan(zi):
                    sale = barras_en_pos >= hold_max
                else:
                    sale = (zi > -umbral_z_salida) or (barras_en_pos >= hold_max)
                if sale:
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if np.isnan(zi):
                    sale = barras_en_pos >= hold_max
                else:
                    sale = (zi < umbral_z_salida) or (barras_en_pos >= hold_max)
                if sale:
                    posicion = 0
                    barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    entradas_largo = entradas_largo_final
    entradas_corto = entradas_corto_final

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto