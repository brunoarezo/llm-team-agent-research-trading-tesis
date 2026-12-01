import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (20, 300, "int"),
    "d_min_pctl": (5.0, 40.0, "float"),
}


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, d_min_pctl):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    zscore = (spread - media) / desv

    d_pctl = desv.rolling(window=500, min_periods=lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=common_index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["d_pctl"] = d_pctl
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, d_min_pctl):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, d_min_pctl)

    zscore = ind["zscore"]
    d_pctl = ind["d_pctl"]

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    valid = zscore.notna() & d_pctl.notna()

    entrada_largo_cond = valid & (zscore < -z_entrada) & (d_pctl >= d_min_pctl)
    entrada_corto_cond = valid & (zscore > z_entrada) & (d_pctl >= d_min_pctl)
    salida_cond_z = valid & (zscore.abs() < z_salida)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.values
    dp_vals = d_pctl.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        z = z_vals[i]
        dp = dp_vals[i]

        if posicion == 0:
            if z < -z_entrada and dp >= d_min_pctl:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > z_entrada and dp >= d_min_pctl:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto