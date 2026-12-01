import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "hora_ventana": (1, 4, "int"),
    "hold_max": (6, 60, "int"),
}


def _preparar(df_a, df_b, ventana):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv

    hora = pd.Series(common_idx.hour, index=common_idx)

    return s, media, desv, z, hora


def indicators(df_a, df_b, ventana, z_ent, hora_ventana, hold_max):
    s, media, desv, z, hora = _preparar(df_a, df_b, ventana)

    hora_cierre_us = 16
    hora_inicio_ventana = hora_cierre_us - hora_ventana
    en_ventana_cierre = (hora >= hora_inicio_ventana) & (hora < hora_cierre_us)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["hora"] = hora
    out["en_ventana_cierre"] = en_ventana_cierre
    return out


def generate_signals(df_a, df_b, ventana, z_ent, hora_ventana, hold_max):
    ind = indicators(df_a, df_b, ventana, z_ent, hora_ventana, hold_max)
    z = ind["z"]
    en_ventana = ind["en_ventana_cierre"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valores = z.to_numpy()
    ventana_valores = en_ventana.to_numpy()

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_valores[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if ventana_valores[i]:
                if zi < -z_ent:
                    posicion = 1
                    barras_en_posicion = 0
                    entradas_largo_np[i] = True
                elif zi > z_ent:
                    posicion = -1
                    barras_en_posicion = 0
                    entradas_corto_np[i] = True
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if zi >= 0 or barras_en_posicion >= hold_max:
                    salidas_largo_np[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if zi <= 0 or barras_en_posicion >= hold_max:
                    salidas_corto_np[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto