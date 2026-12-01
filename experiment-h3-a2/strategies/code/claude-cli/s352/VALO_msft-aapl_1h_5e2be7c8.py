import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 70, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max):
    df_a_al, df_b_al, idx = _alinear(df_a, df_b)

    log_a = np.log(df_a_al["close"])
    log_b = np.log(df_b_al["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    z_prev = z.shift(1)

    # marca de primera barra de cada sesión (fecha calendario distinta de la barra anterior)
    fechas = pd.Series(idx.date, index=idx)
    es_primera_de_sesion = fechas != fechas.shift(1)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_valida = z.notna() & z_prev.notna() & (~es_primera_de_sesion)

    cruce_bajo = cond_valida & (z < -umbral_z) & (z_prev >= -umbral_z)
    cruce_alto = cond_valida & (z > umbral_z) & (z_prev <= umbral_z)

    # estado de posición: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.values
    cruce_bajo_vals = cruce_bajo.values
    cruce_alto_vals = cruce_alto.values

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if estado != 0:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if abs(zi) < umbral_salida:
                    salir = True
                elif estado == 1 and zi > umbral_stop:
                    salir = True
                elif estado == -1 and zi < -umbral_stop:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if estado == 1:
                    s_largo[i] = True
                else:
                    s_corto[i] = True
                estado = 0
                barras_en_pos = 0
                continue

        if estado == 0:
            if cruce_bajo_vals[i]:
                e_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif cruce_alto_vals[i]:
                e_corto[i] = True
                estado = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(e_largo, index=idx)
    salidas_largo = pd.Series(s_largo, index=idx)
    entradas_corto = pd.Series(e_corto, index=idx)
    salidas_corto = pd.Series(s_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto