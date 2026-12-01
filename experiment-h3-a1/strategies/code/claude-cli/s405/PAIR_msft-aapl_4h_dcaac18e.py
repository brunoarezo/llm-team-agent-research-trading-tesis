import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_vol": (10, 80, "int"),
    "vent_spread": (3, 25, "int"),
    "vent_z": (30, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_max": (4, 30, "int"),
}


def _spread_zscore(df_a, df_b, vent_vol, vent_spread, vent_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    vol_a = ret_a.rolling(vent_vol).std()
    vol_b = ret_b.rolling(vent_vol).std()

    ret_a_norm = ret_a / vol_a
    ret_b_norm = ret_b / vol_b

    diff_norm = ret_a_norm - ret_b_norm
    spread = diff_norm.rolling(vent_spread).sum()

    media = spread.rolling(vent_z).mean()
    desv = spread.rolling(vent_z).std()
    zscore = (spread - media) / desv

    out = pd.DataFrame(index=common_idx)
    out["ret_a_norm"] = ret_a_norm
    out["ret_b_norm"] = ret_b_norm
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def indicators(df_a, df_b, vent_vol, vent_spread, vent_z, z_entrada, hold_max):
    return _spread_zscore(df_a, df_b, vent_vol, vent_spread, vent_z)


def generate_signals(df_a, df_b, vent_vol, vent_spread, vent_z, z_entrada, hold_max):
    ind = _spread_zscore(df_a, df_b, vent_vol, vent_spread, vent_z)
    zscore = ind["zscore"]
    idx = zscore.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values
    estado = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            continue

        if estado == 1:
            barras_en_pos += 1
            if z >= 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
                continue

        elif estado == -1:
            barras_en_pos += 1
            if z <= 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
                continue

        if estado == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto