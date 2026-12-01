import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_floor_pct": (5.0, 40.0, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_floor_pct, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    desv_corta = spread.rolling(window=20, min_periods=20).std(ddof=0)
    vol_floor = desv_corta.rolling(window=ventana, min_periods=ventana).quantile(
        vol_floor_pct / 100.0
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_corta"] = desv_corta
    out["vol_floor"] = vol_floor
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_floor_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_floor_pct, hold_max)
    z = ind["z"]
    desv_corta = ind["desv_corta"]
    vol_floor = ind["vol_floor"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    activo_valido = desv_corta >= vol_floor

    z_vals = z.to_numpy()
    activo_vals = activo_valido.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        act = activo_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if act and zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif act and zi >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= 0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= 0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto