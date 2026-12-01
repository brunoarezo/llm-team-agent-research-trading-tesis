import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "vol_floor_pct": (5.0, 40.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, vol_floor_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    vol_umbral = desv.rolling(window=ventana, min_periods=ventana).quantile(vol_floor_pct / 100.0)
    vol_ok = desv > vol_umbral

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_umbral"] = vol_umbral
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, vol_floor_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, vol_floor_pct, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & vol_ok.notna()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if pos == 0:
            if vol_ok_vals[i] and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif vol_ok_vals[i] and zi > umbral_z:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto