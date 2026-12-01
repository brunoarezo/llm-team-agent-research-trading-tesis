import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_max": (10, 100, "int"),
    "z_ruptura": (3.0, 6.0, "float"),
    "percentil_vol": (50.0, 95.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, barras_max, z_ruptura, percentil_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    ret_acum_a = close_a.pct_change(ventana)
    ret_acum_b = close_b.pct_change(ventana)

    vol_a = ret_a.rolling(ventana).std()
    vol_b = ret_b.rolling(ventana).std()

    zret_a = ret_acum_a / vol_a
    zret_b = ret_acum_b / vol_b

    spread = zret_b - zret_a  # b=xagusd, a=xauusd

    media_spread = spread.rolling(ventana).mean()
    std_spread = spread.rolling(ventana).std()
    z_spread = (spread - media_spread) / std_spread

    # Volatilidad realizada del oro (xauusd, df_a) y su percentil histórico
    vol_oro = ret_a.rolling(ventana).std()
    percentil_oro = vol_oro.rolling(250).rank(pct=True) * 100.0

    filtro_vol_ok = percentil_oro < percentil_vol

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["zret_a"] = zret_a
    out["zret_b"] = zret_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["z_spread"] = z_spread
    out["vol_oro"] = vol_oro
    out["percentil_oro"] = percentil_oro
    out["filtro_vol_ok"] = filtro_vol_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, barras_max, z_ruptura, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, barras_max, z_ruptura, percentil_vol)

    z = ind["z_spread"]
    filtro_ok = ind["filtro_vol_ok"]

    z_valid = z.notna()

    # Condiciones base de entrada (dislocación de la plata frente al oro)
    cond_largo = (z < -umbral_z) & filtro_ok & z_valid
    cond_corto = (z > umbral_z) & filtro_ok & z_valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values
    z_valid_vals = z_valid.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        zi_ok = z_valid_vals[i]

        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = False
            if zi_ok and zi >= 0.0:
                salir = True
            elif zi_ok and zi <= -z_ruptura:
                salir = True
            elif barras_en_posicion >= barras_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if zi_ok and zi <= 0.0:
                salir = True
            elif zi_ok and zi >= z_ruptura:
                salir = True
            elif barras_en_posicion >= barras_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto