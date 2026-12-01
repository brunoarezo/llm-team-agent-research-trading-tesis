import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_lookback_mult": (2, 8, "int"),
}


def _spread_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - media) / std.replace(0, np.nan)
    return spread, media, std, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_lookback_mult):
    spread, media, std, z = _spread_z(df_a, df_b, lookback)

    long_window = lookback * vol_lookback_mult
    std_mediana_larga = std.rolling(long_window, min_periods=long_window).median()
    dispersion_suficiente = std > std_mediana_larga

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_movil"] = media
    out["desv_std"] = std
    out["z"] = z
    out["std_mediana_larga"] = std_mediana_larga
    out["dispersion_suficiente"] = dispersion_suficiente
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_lookback_mult):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_lookback_mult)
    z = ind["z"]
    dispersion_ok = ind["dispersion_suficiente"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    disp_vals = dispersion_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        if posicion == 0:
            if di and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif di and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto