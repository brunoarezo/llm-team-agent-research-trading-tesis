import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_a_mediana = vol_a.rolling(window=ventana, min_periods=ventana).median()
    vol_b_mediana = vol_b.rolling(window=ventana, min_periods=ventana).median()

    ambas_activas = (vol_a > vol_a_mediana) & (vol_b > vol_b_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a_mediana"] = vol_a_mediana
    out["vol_b_mediana"] = vol_b_mediana
    out["ambas_activas"] = ambas_activas

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max)
    z = ind["z"]
    activas = ind["ambas_activas"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    activas_vals = activas.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        act = activas_vals[i]

        if np.isnan(zv):
            continue

        if posicion == 0:
            if act and zv < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif act and zv > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if zv >= 0 or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if zv <= 0 or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto