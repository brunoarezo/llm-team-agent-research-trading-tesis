import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (60, 200, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    df = pd.DataFrame(index=close_a.index.union(close_b.index)).sort_index()
    df["close_a"] = close_a.reindex(df.index)
    df["close_b"] = close_b.reindex(df.index)

    valid = df["close_a"].notna() & df["close_b"].notna()

    log_a = np.log(df["close_a"])
    log_b = np.log(df["close_b"])
    spread = log_a - log_b
    spread = spread.where(valid)

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (spread - media) / desv
    z = z.where(desv > 0)

    out = pd.DataFrame(index=df.index)
    out["valid"] = valid
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, z_stop, hold_max)
    idx = ind.index

    z = ind["z"]
    valid = ind["valid"]
    z_prev = z.shift(1)

    cruza_abajo_entrada = (z < -z_entrada) & (z_prev >= -z_entrada)
    cruza_arriba_entrada = (z > z_entrada) & (z_prev <= z_entrada)

    entradas_largo_raw = cruza_abajo_entrada & valid & z.notna() & z_prev.notna()
    entradas_corto_raw = cruza_arriba_entrada & valid & z.notna() & z_prev.notna()

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    entradas_largo_vals = entradas_largo_raw.values
    entradas_corto_vals = entradas_corto_raw.values

    out_entradas_largo = np.zeros(len(idx), dtype=bool)
    out_salidas_largo = np.zeros(len(idx), dtype=bool)
    out_entradas_corto = np.zeros(len(idx), dtype=bool)
    out_salidas_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        es_valida = valid_vals[i] and not math.isnan(zi) if not (zi is None) else False
        if valid_vals[i] and not pd.isna(zi):
            es_valida = True
        else:
            es_valida = False

        if posicion == 1:
            barras_en_pos += 1
            if not es_valida:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                continue
            if abs(zi) <= z_salida or abs(zi) >= z_stop or barras_en_pos >= hold_max:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == -1:
            barras_en_pos += 1
            if not es_valida:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                continue
            if abs(zi) <= z_salida or abs(zi) >= z_stop or barras_en_pos >= hold_max:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        # posicion == 0: plana, buscar entrada
        if not es_valida:
            continue

        if entradas_largo_vals[i]:
            out_entradas_largo[i] = True
            posicion = 1
            barras_en_pos = 0
        elif entradas_corto_vals[i]:
            out_entradas_corto[i] = True
            posicion = -1
            barras_en_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto