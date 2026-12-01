import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _log_spread(df_a, df_b, ventana):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()
    # gbpusd (A) menos eurgbp (B) con signo invertido: A + B_invertido
    cum_a = ret_a.rolling(ventana, min_periods=ventana).sum()
    cum_b = (-ret_b).rolling(ventana, min_periods=ventana).sum()
    spread = cum_a - cum_b
    return spread


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    spread = _log_spread(df_a, df_b, ventana)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    # percentil 25 de la desviación de las últimas 250 barras (histórico, sin mirar futuro)
    desv_pct25 = desv.rolling(250, min_periods=ventana).quantile(0.25)
    filtro_vol = desv > desv_pct25

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_pct25"] = desv_pct25
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok = filtro_vol.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_ok[i]

        if not np.isfinite(zi):
            # sin datos suficientes, no se opera; si hay posicion abierta se mantiene
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if vi and zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto