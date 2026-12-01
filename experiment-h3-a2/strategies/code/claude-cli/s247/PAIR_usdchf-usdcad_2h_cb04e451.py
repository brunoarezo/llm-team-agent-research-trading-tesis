import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwin": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    norm_a = log_a - log_a.iloc[0]
    norm_b = log_b - log_b.iloc[0]
    return norm_a - norm_b


def _realized_vol(close, zwin):
    ret = np.log(close).diff()
    return ret.rolling(zwin).std()


def indicators(df_a, df_b, zwin, z_entrada, z_salida, z_stop, hold_max):
    spread = _spread(df_a, df_b)
    media = spread.rolling(zwin).mean()
    desv = spread.rolling(zwin).std()
    z = (spread - media) / desv.replace(0, np.nan)

    vol_a = _realized_vol(df_a["close"], zwin)
    vol_b = _realized_vol(df_b["close"], zwin)

    mediana_vol_a = vol_a.rolling(500, min_periods=zwin).median()
    mediana_vol_b = vol_b.rolling(500, min_periods=zwin).median()

    regimen_estable = (vol_a < mediana_vol_a) & (vol_b < mediana_vol_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["mediana_vol_a"] = mediana_vol_a
    out["mediana_vol_b"] = mediana_vol_b
    out["regimen_estable"] = regimen_estable
    return out


def generate_signals(df_a, df_b, zwin, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, zwin, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    estable = ind["regimen_estable"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    estable_vals = estable.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        est_i = estable_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if est_i and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif est_i and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto