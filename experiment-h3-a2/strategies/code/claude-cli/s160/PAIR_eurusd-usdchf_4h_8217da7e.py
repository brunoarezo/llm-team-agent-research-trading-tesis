import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_ratio_min": (0.8, 1.3, "float"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a + log_b
    return r


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_ratio_min):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    r = _residual(df_a, df_b)

    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std()
    desv_mediana = desv.rolling(window=lookback, min_periods=lookback).median()

    z = (r - media) / desv

    out = pd.DataFrame(index=idx)
    out["residuo"] = r
    out["media"] = media
    out["desv"] = desv
    out["desv_mediana"] = desv_mediana
    out["z"] = z
    out["vol_ratio"] = desv / desv_mediana

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_ratio_min):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_ratio_min)
    idx = ind.index

    z = ind["z"]
    vol_ok = ind["vol_ratio"] > vol_ratio_min
    valid = z.notna() & vol_ok

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    n = len(idx)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        entra_largo = False
        sale_largo = False
        entra_corto = False
        sale_corto = False

        if position == 0:
            if vi:
                if zi < -z_entry:
                    entra_largo = True
                    position = 1
                    barras_en_pos = 0
                elif zi > z_entry:
                    entra_corto = True
                    position = -1
                    barras_en_pos = 0
        elif position == 1:
            barras_en_pos += 1
            if (not np.isnan(zi) and abs(zi) < z_exit) or barras_en_pos >= hold_max:
                sale_largo = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            if (not np.isnan(zi) and abs(zi) < z_exit) or barras_en_pos >= hold_max:
                sale_corto = True
                position = 0
                barras_en_pos = 0

        entradas_largo.iloc[i] = entra_largo
        salidas_largo.iloc[i] = sale_largo
        entradas_corto.iloc[i] = entra_corto
        salidas_corto.iloc[i] = sale_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto