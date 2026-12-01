import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_mult": (1.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0.0, np.nan)

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_total = vol_a.fillna(0.0) + vol_b.fillna(0.0)
    vol_prev = vol_total.shift(1)
    vol_mediana = vol_prev.rolling(100, min_periods=20).median()
    filtro_actividad = vol_prev <= (vol_mult * vol_mediana)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_total"] = vol_total
    out["vol_prev"] = vol_prev
    out["vol_mediana"] = vol_mediana
    out["filtro_actividad"] = filtro_actividad
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_mult, hold_max)
    z = ind["z"]
    filtro = ind["filtro_actividad"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if fi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto