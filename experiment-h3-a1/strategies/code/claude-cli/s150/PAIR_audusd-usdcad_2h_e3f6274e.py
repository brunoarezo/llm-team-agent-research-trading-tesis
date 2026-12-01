import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "amp_lookback": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, amp_lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    desv_mediana = desv.rolling(amp_lookback, min_periods=amp_lookback).median()
    amplitud_ok = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["amplitud_ok"] = amplitud_ok
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, amp_lookback):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, amp_lookback)
    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & amplitud_ok.notna()

    z_vals = z.values
    amp_vals = amplitud_ok.values
    valido_vals = valido.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ruptura_largo = -3.5 * entry_z
    ruptura_corto = 3.5 * entry_z

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        amp_i = amp_vals[i]

        if en_largo:
            barras_en_pos += 1
            if zi >= -exit_z or barras_en_pos >= hold_max or zi < ruptura_largo:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi <= exit_z or barras_en_pos >= hold_max or zi > ruptura_corto:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        # sin posicion: evaluar entrada
        if zi < -entry_z and amp_i:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif zi > entry_z and amp_i:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto