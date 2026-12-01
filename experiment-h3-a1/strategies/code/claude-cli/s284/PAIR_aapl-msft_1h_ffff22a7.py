import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _log_ratio(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return r, common_idx


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    r, common_idx = _log_ratio(df_a, df_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = r.rolling(window=ventana, min_periods=ventana).std().shift(1)
    r_prev = r.shift(1)

    z = (r_prev - media) / desv
    z = z.where(desv > 0)

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = r
    out["media_movil"] = media
    out["desv_movil"] = desv
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z_score"]

    valid = z.notna()

    entradas_largo = (z < -umbral_z_entrada) & valid
    entradas_corto = (z > umbral_z_entrada) & valid
    cruce_salida = (z.abs() < umbral_z_salida) & valid

    n = len(z)
    idx = z.index

    entradas_largo_final = pd.Series(False, index=idx)
    salidas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)
    salidas_corto_final = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_arr = cruce_salida.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entradas_largo_arr[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = salida_arr[i] or barras_en_pos >= hold_max
            if debe_salir:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo_final = pd.Series(el, index=idx)
    salidas_largo_final = pd.Series(sl, index=idx)
    entradas_corto_final = pd.Series(ec, index=idx)
    salidas_corto_final = pd.Series(sc, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )