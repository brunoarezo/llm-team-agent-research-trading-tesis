import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "max_hold": (5, 120, "int"),
}


def _compute_zscore(df_a, df_b, ventana):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    # Sintética: invertir el signo del retorno de usdchf (df_b) para alinear
    # la exposición al dólar con eurusd (df_a).
    ret_b_sintetico = -ret_b

    spread_ret = ret_a - ret_b_sintetico

    spread_acum = spread_ret.rolling(window=ventana, min_periods=ventana).sum()
    spread_media = spread_acum.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread_acum.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread_acum - spread_media) / spread_std.replace(0.0, np.nan)

    return spread_ret, spread_acum, spread_media, spread_std, zscore


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold):
    spread_ret, spread_acum, spread_media, spread_std, zscore = _compute_zscore(
        df_a, df_b, ventana
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread_ret"] = spread_ret
    out["spread_acum"] = spread_acum
    out["spread_media"] = spread_media
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    out["stop_z"] = stop_z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold):
    _, _, _, _, zscore = _compute_zscore(df_a, df_b, ventana)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if z < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            salir = (abs(z) < exit_z) or (z < -stop_z) or (barras_en_posicion >= max_hold)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            salir = (abs(z) < exit_z) or (z > stop_z) or (barras_en_posicion >= max_hold)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto