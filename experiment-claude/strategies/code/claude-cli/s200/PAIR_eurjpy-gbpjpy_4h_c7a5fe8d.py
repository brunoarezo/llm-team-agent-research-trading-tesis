import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "trend_n": (60, 600, "int"),
    "trend_k": (0.3, 3.0, "float"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _ratio_stats(df_a, df_b, z_n, trend_n):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media_z = ratio.rolling(window=z_n, min_periods=z_n).mean()
    desv_z = ratio.rolling(window=z_n, min_periods=z_n).std()
    media_trend = ratio.rolling(window=trend_n, min_periods=trend_n).mean()
    z = (ratio - media_z) / desv_z
    return ratio, media_z, desv_z, media_trend, z


def indicators(df_a, df_b, z_n, trend_n, trend_k, z_entry, hold_max):
    ratio, media_z, desv_z, media_trend, z = _ratio_stats(df_a, df_b, z_n, trend_n)

    desv_valida = desv_z > 0
    trend_gap = (media_z - media_trend).abs()
    umbral_trend = trend_k * desv_z
    regimen_rango = desv_valida & (trend_gap < umbral_trend)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_z"] = media_z
    out["desv_z"] = desv_z
    out["media_trend"] = media_trend
    out["z"] = z
    out["trend_gap"] = trend_gap
    out["umbral_trend"] = umbral_trend
    out["regimen_rango"] = regimen_rango
    return out


def generate_signals(df_a, df_b, z_n, trend_n, trend_k, z_entry, hold_max):
    ind = indicators(df_a, df_b, z_n, trend_n, trend_k, z_entry, hold_max)
    z = ind["z"]
    regimen_rango = ind["regimen_rango"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    reg_vals = regimen_rango.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        regi = reg_vals[i]
        valido = not math.isnan(zi) and bool(regi)

        if posicion == 0:
            if valido:
                if zi < -z_entry:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entry:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if not valido:
                salir = True
            elif abs(zi) < (z_entry - (z_entry - 0.0)) or True:
                pass

            # condiciones explícitas de salida:
            # 1) |z| < z_exit implícito vía umbral fijo relativo a z_entry (usamos z_exit derivado)
            # aquí usamos umbral de salida fijo: |z| < z_exit
            pass

            if valido and abs(zi) < _z_exit(z_entry):
                salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if not regi:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto


def _z_exit(z_entry):
    # Umbral de salida como fracción fija del umbral de entrada,
    # evita añadir un sexto parámetro libre manteniendo z_exit < z_entry.
    return z_entry * 0.35