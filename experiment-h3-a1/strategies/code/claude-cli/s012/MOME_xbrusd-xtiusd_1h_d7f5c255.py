import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_tick": (3, 15, "int"),
    "vent_mediana": (120, 400, "int"),
    "vent_z": (240, 720, "int"),
    "umbral_z": (0.25, 1.25, "float"),
    "barras_max": (12, 48, "int"),
}


def _ratio_actividad(df, vent_tick, vent_mediana):
    vol_tick = df["volume"].rolling(vent_tick).sum()
    mediana = df["volume"].rolling(vent_mediana).median() * vent_tick
    ratio = vol_tick / mediana
    return ratio.shift(1)


def indicators(df_a, df_b, vent_tick, vent_mediana, vent_z, umbral_z, barras_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ratio_a = _ratio_actividad(a, vent_tick, vent_mediana)
    ratio_b = _ratio_actividad(b, vent_tick, vent_mediana)

    d = ratio_a - ratio_b

    media_d = d.rolling(vent_z).mean()
    std_d = d.rolling(vent_z).std()
    z_d = (d - media_d) / std_d

    ret_a = (a["close"].shift(1) / a["close"].shift(1 + vent_tick)) - 1.0
    ret_b = (b["close"].shift(1) / b["close"].shift(1 + vent_tick)) - 1.0
    diff_ret = ret_a - ret_b

    out = pd.DataFrame(index=idx)
    out["ratio_a"] = ratio_a
    out["ratio_b"] = ratio_b
    out["d"] = d
    out["media_d"] = media_d
    out["std_d"] = std_d
    out["z_d"] = z_d
    out["diff_ret"] = diff_ret
    return out


def generate_signals(df_a, df_b, vent_tick, vent_mediana, vent_z, umbral_z, barras_max):
    ind = indicators(df_a, df_b, vent_tick, vent_mediana, vent_z, umbral_z, barras_max)
    idx = ind.index

    z_d = ind["z_d"]
    diff_ret = ind["diff_ret"]
    d = ind["d"]

    cond_barato = (z_d > umbral_z) & (diff_ret > 0)
    cond_caro = (z_d < -umbral_z) & (diff_ret < 0)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0
    d_prev = np.nan

    valid = ind[["d", "z_d", "diff_ret"]].notna().all(axis=1)

    for i, ts in enumerate(idx):
        d_actual = d.iloc[i]
        es_valido = bool(valid.iloc[i])

        cruzo_cero = False
        if not math.isnan(d_prev) and not math.isnan(d_actual):
            if (d_prev > 0 and d_actual <= 0) or (d_prev < 0 and d_actual >= 0):
                cruzo_cero = True

        if en_largo:
            barras_en_pos += 1
            if cruzo_cero or barras_en_pos >= barras_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruzo_cero or barras_en_pos >= barras_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if es_valido and not en_largo and not en_corto:
            if bool(cond_barato.iloc[i]):
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(cond_caro.iloc[i]):
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

        if not math.isnan(d_actual):
            d_prev = d_actual

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto