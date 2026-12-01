import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (40, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "disp_mult": (1.1, 2.5, "float"),
    "hold_max": (24, 150, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, disp_mult, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    desv_mediana = desv.rolling(window=500, min_periods=lookback).median()
    regimen_ok = desv <= (disp_mult * desv_mediana)

    out = pd.DataFrame(index=common_index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, disp_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, disp_mult, hold_max)

    idx = ind.index
    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    valid = z.notna() & regimen_ok

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    entradas_corto_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        es_valida = valid_vals[i]

        if posicion == 0:
            if es_valida and zi < -z_entry:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif es_valida and zi > z_entry:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and abs(zi) < z_exit) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (not np.isnan(zi) and abs(zi) < z_exit) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto