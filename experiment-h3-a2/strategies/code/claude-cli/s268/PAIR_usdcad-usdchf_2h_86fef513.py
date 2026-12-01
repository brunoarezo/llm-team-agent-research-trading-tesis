import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ancla": (150, 450, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "max_deriva": (0.3, 1.5, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana_ancla, umbral_z, umbral_salida, max_deriva, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana_ancla, min_periods=ventana_ancla).mean()
    desv = log_ratio.rolling(window=ventana_ancla, min_periods=ventana_ancla).std()

    z = (log_ratio - media) / desv

    ventana_deriva = max(int(ventana_ancla // 4), 1)
    media_pasada = media.shift(ventana_deriva)
    deriva = (media - media_pasada) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_ancla"] = media
    out["desv_ancla"] = desv
    out["z"] = z
    out["deriva"] = deriva
    return out


def generate_signals(df_a, df_b, ventana_ancla, umbral_z, umbral_salida, max_deriva, hold_max):
    ind = indicators(df_a, df_b, ventana_ancla, umbral_z, umbral_salida, max_deriva, hold_max)
    z = ind["z"]
    deriva = ind["deriva"]

    z_prev = z.shift(1)
    deriva_ok = deriva.abs() < max_deriva

    cruce_bajo = (z < -umbral_z) & (z_prev >= -umbral_z)
    cruce_alto = (z > umbral_z) & (z_prev <= umbral_z)

    entradas_largo_raw = cruce_bajo & deriva_ok
    entradas_corto_raw = cruce_alto & deriva_ok

    valid = z.notna() & z_prev.notna() & deriva.notna()
    entradas_largo_raw = entradas_largo_raw & valid
    entradas_corto_raw = entradas_corto_raw & valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    entradas_largo_vals = entradas_largo_raw.values
    entradas_corto_vals = entradas_corto_raw.values

    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi) if zi is not None else False

        if posicion == 0:
            if entradas_largo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if z_valido and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto