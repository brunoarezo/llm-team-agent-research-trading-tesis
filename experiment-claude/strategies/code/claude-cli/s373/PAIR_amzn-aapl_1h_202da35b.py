import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana).mean().shift(1)
    desv = r.rolling(ventana).std().shift(1)

    desv_mediana = desv.rolling(250, min_periods=20).median()

    z = (r - media) / desv

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["desv_mediana"] = desv_mediana
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    desv = ind["desv"]
    desv_mediana = ind["desv_mediana"]

    idx = ind.index
    n = len(idx)

    desv_valida = desv >= (0.5 * desv_mediana)
    valid = z.notna() & desv_valida

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    valid_vals = valid.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if posicion == 0:
            if vi and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if np.isnan(zi):
                salir = True
            else:
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
                elif barras_en_pos >= hold_max:
                    salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if np.isnan(zi):
                salir = True
            else:
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
                elif barras_en_pos >= hold_max:
                    salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto