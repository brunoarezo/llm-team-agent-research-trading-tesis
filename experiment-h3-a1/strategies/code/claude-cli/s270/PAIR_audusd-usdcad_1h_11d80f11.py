import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "vol_cap": (1.5, 5.0, "float"),
    "hold_max": (10, 300, "int"),
}


def _residuo(df_a, df_b, lookback):
    # df_a = audusd, df_b = usdcad
    inv_cad = 1.0 / df_b["close"]
    log_a = np.log(df_a["close"])
    log_inv_cad = np.log(inv_cad)
    spread = log_a - log_inv_cad
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()
    residuo = spread - media
    return spread, media, desv, residuo


def indicators(df_a, df_b, lookback, entry_z, exit_z, vol_cap, hold_max):
    spread, media, desv, residuo = _residuo(df_a, df_b, lookback)

    z = residuo / desv.replace(0, np.nan)

    desv_mediana_hist = desv.rolling(window=250, min_periods=lookback).median()
    ratio_vol = desv / desv_mediana_hist.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread_log"] = spread
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["residuo"] = residuo
    out["z_score"] = z
    out["desv_mediana_hist"] = desv_mediana_hist
    out["ratio_vol"] = ratio_vol
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, vol_cap, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, vol_cap, hold_max)

    residuo = ind["residuo"]
    desv = ind["desv_tipica"]
    z = ind["z_score"]
    ratio_vol = ind["ratio_vol"]

    valido = residuo.notna() & desv.notna() & z.notna() & ratio_vol.notna()
    regimen_ok = valido & (ratio_vol <= vol_cap)

    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    regimen_vals = regimen_ok.values

    n = len(df_a.index)
    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if estado == 1:
            barras_en_pos += 1
            if zi >= -exit_z or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= exit_z or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                estado = 0
                barras_en_pos = 0

        if estado == 0 and regimen_vals[i]:
            if zi < -entry_z:
                entradas_largo_arr[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto_arr[i] = True
                estado = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto