import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (20, 200, "int"),
    "ventana_vol": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana_media, ventana_vol, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana_media, min_periods=ventana_media).mean()
    vol = spread.rolling(window=ventana_vol, min_periods=ventana_vol).std()
    z = (spread - media) / vol
    vol_mediana = vol.expanding(min_periods=ventana_vol).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["vol"] = vol
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    return out


def generate_signals(df_a, df_b, ventana_media, ventana_vol, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_media, ventana_vol, z_entrada, z_salida, hold_max)

    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy(copy=True)
    vol_vals = ind["vol"].to_numpy(copy=True)
    vol_med_vals = ind["vol_mediana"].to_numpy(copy=True)

    valid = ~np.isnan(z_vals) & ~np.isnan(vol_vals) & ~np.isnan(vol_med_vals)
    vol_ok = valid & (vol_vals > vol_med_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        if position == 0:
            if vol_ok[i] and z_vals[i] < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok[i] and z_vals[i] > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = abs(z_vals[i]) < z_salida or bars_in_pos >= hold_max
            if position == 1 and salir:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and salir:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto