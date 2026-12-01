import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = s.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (s - media) / desv

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruces de entrada: primer cruce del umbral (evita acumular en la misma dislocación)
    cruza_abajo = (z < -z_entry) & (z_prev >= -z_entry)
    cruza_arriba = (z > z_entry) & (z_prev <= z_entry)

    z_vals = z.values
    cruza_abajo_vals = cruza_abajo.values
    cruza_arriba_vals = cruza_arriba.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and cruza_abajo_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and cruza_arriba_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido:
                if abs(zi) < z_exit:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto