import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    desv_mediana_500 = desv.rolling(500, min_periods=ventana).median()
    filtro_regimen = desv <= (vol_cap * desv_mediana_500)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_mediana_500"] = desv_mediana_500
    out["filtro_regimen"] = filtro_regimen

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_cap, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_cap, hold_max)
    z = ind["z"]
    filtro_regimen = ind["filtro_regimen"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    filtro_vals = filtro_regimen.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi) or not np.isfinite(fi if isinstance(fi, (int, float)) else 1.0):
            pass

        valido = not np.isnan(zi) and bool(fi) if fi == fi else False

        if posicion == 0:
            if valido and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_z = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            salir_tiempo = barras_en_pos >= hold_max
            if salir_z or salir_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_z = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            salir_tiempo = barras_en_pos >= hold_max
            if salir_z or salir_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto