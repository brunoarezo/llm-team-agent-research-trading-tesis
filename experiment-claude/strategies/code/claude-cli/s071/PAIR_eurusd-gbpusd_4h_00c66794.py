import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_lookback": (40, 400, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    regimen_activo = desv > desv_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_activo"] = regimen_activo
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_lookback)
    z = ind["z"]
    regimen_activo = ind["regimen_activo"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & regimen_activo

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if estado == 0:
            if vi and zi <= -entry_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif vi and zi >= entry_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if not math.isnan(zi) and abs(zi) <= exit_z:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
            elif barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if not math.isnan(zi) and abs(zi) <= exit_z:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
            elif barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto