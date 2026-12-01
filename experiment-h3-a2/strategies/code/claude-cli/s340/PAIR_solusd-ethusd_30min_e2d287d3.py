import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_spread(df_a, df_b, z_lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.reindex(idx)
    log_b = log_b.reindex(idx)

    spread = log_a - log_b

    media = spread.rolling(window=z_lookback, min_periods=z_lookback).mean()
    desv = spread.rolling(window=z_lookback, min_periods=z_lookback).std()

    z = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, z_lookback, z_entrada, z_salida, hold_max):
    spread, media, desv, z = _compute_spread(df_a, df_b, z_lookback)

    out = pd.DataFrame(index=spread.index)
    out["log_close_a"] = np.log(df_a["close"]).reindex(spread.index)
    out["log_close_b"] = np.log(df_b["close"]).reindex(spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, z_lookback, z_entrada, z_salida, hold_max):
    spread, media, desv, z = _compute_spread(df_a, df_b, z_lookback)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if estado != 0 else 0
            continue

        if estado == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto