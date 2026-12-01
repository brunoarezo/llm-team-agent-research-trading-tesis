import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pct": (50.0, 95.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, vol_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desvio.replace(0, np.nan)

    vol_percentil = desvio.rolling(window=200, min_periods=ventana).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["vol_percentil"] = vol_percentil
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, vol_pct):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, vol_pct)
    z = ind["z"]
    vol_percentil = ind["vol_percentil"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    regimen_ok = vol_percentil < vol_pct

    z_vals = z.values
    regimen_vals = regimen_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ok = regimen_vals[i]

        if np.isnan(zi) or not ok:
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
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto