import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwin": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, zwin, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=zwin, min_periods=zwin).mean()
    desv = spread.rolling(window=zwin, min_periods=zwin).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    vol_pct = desv.rolling(window=400, min_periods=100).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_pct"] = vol_pct

    return out


def generate_signals(df_a, df_b, zwin, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, zwin, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    vol_pct = ind["vol_pct"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    filtro_vol = vol_pct > 0.30

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_salida or zi < -z_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_salida or zi > z_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto