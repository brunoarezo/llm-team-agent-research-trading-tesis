import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, n_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    spread = spread.loc[df_a.index.intersection(df_b.index)]

    media = spread.rolling(window=n_lookback, min_periods=n_lookback).mean()
    std = spread.rolling(window=n_lookback, min_periods=n_lookback).std()
    z = (spread - media) / std

    return spread, media, std, z


def indicators(df_a, df_b, n_lookback, z_entry, z_exit, hold_max):
    spread, media, std, z = _spread_zscore(df_a, df_b, n_lookback)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, n_lookback, z_entry, z_exit, hold_max):
    _, _, _, z = _spread_zscore(df_a, df_b, n_lookback)
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if estado == 1:
                if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    estado = 0
                    barras_en_posicion = 0
            elif estado == -1:
                if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    estado = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto