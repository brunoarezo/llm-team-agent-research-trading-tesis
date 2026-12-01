import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "umbral_vol": (0.5, 1.0, "float"),
    "max_bars": (10, 100, "int"),
}


def indicators(df_a, df_b, n_z, umbral_z, salida_z, umbral_vol, max_bars):
    n_z_i = int(round(n_z))
    max_bars_i = int(round(max_bars))
    vol_window = 3 * n_z_i

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(n_z_i, min_periods=n_z_i).mean()
    desv = spread.rolling(n_z_i, min_periods=n_z_i).std()
    z = (spread - media) / desv

    diff_spread = spread.diff()
    vol = diff_spread.rolling(n_z_i, min_periods=n_z_i).std()
    vol_media = vol.rolling(vol_window, min_periods=vol_window).mean()
    ratio_vol = vol / vol_media

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol"] = vol
    out["vol_media"] = vol_media
    out["ratio_vol"] = ratio_vol
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, salida_z, umbral_vol, max_bars):
    n_z_i = int(round(n_z))
    max_bars_i = int(round(max_bars))

    ind = indicators(df_a, df_b, n_z, umbral_z, salida_z, umbral_vol, max_bars)
    z = ind["z"]
    ratio_vol = ind["ratio_vol"]

    valido = z.notna() & ratio_vol.notna()

    regimen_tranquilo = valido & (ratio_vol < umbral_vol)

    entradas_largo = regimen_tranquilo & (z < -umbral_z)
    entradas_corto = regimen_tranquilo & (z > umbral_z)

    ruptura = valido & (z.abs() > 3 * umbral_z)
    vuelta_media = valido & (z.abs() <= salida_z)

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    ruptura_arr = ruptura.to_numpy()
    vuelta_media_arr = vuelta_media.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            if vuelta_media_arr[i] or ruptura_arr[i] or barras_en_posicion >= max_bars_i:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if vuelta_media_arr[i] or ruptura_arr[i] or barras_en_posicion >= max_bars_i:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    entradas_largo_final = entradas_largo & (~entradas_corto)
    entradas_corto_final = entradas_corto & (~entradas_largo)

    entradas_largo_final = pd.Series(entradas_largo_final, index=df_a.index)
    entradas_corto_final = pd.Series(entradas_corto_final, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto