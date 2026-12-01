import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, vol_cap):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = close_a - close_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    vol_mediana = desv.rolling(window=500, min_periods=ventana).median()
    regimen_ok = desv < (vol_cap * vol_mediana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, vol_cap):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, hold_max, vol_cap)
    idx = ind.index
    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    regimen_vals = regimen_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not (math.isnan(zi) if zi is not None else True)

        if posicion == 0:
            if valido and regimen_vals[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if valido and abs(zi) <= umbral_salida_z:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto