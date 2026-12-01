import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "vol_n": (5, 40, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(lookback).mean()
    desv = spread.rolling(lookback).std()
    z = (spread - media) / desv

    vol_recent = spread.rolling(vol_n).std()
    vol_mediana_hist = desv.expanding().median()
    vol_activa = vol_recent > vol_mediana_hist

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_recent"] = vol_recent
    out["vol_mediana_hist"] = vol_mediana_hist
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, lookback, entry_z, vol_n, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, vol_n, hold_max)
    z = ind["z"]
    vol_activa = ind["vol_activa"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_prev = z.shift(1)

    cond_entrada_largo = (z < -entry_z) & (z_prev >= -entry_z) & vol_activa & z.notna() & z_prev.notna()
    cond_entrada_corto = (z > entry_z) & (z_prev <= entry_z) & vol_activa & z.notna() & z_prev.notna()

    z_vals = z.values
    entrada_l = cond_entrada_largo.values
    entrada_c = cond_entrada_corto.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    out_el = np.zeros(n, dtype=bool)
    out_sl = np.zeros(n, dtype=bool)
    out_ec = np.zeros(n, dtype=bool)
    out_sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        cruzo_cero = False

        if posicion != 0:
            barras_en_pos += 1
            if not math.isnan(zi):
                if posicion == 1 and zi >= 0:
                    cruzo_cero = True
                elif posicion == -1 and zi <= 0:
                    cruzo_cero = True

            salida_por_tiempo = barras_en_pos >= hold_max

            if cruzo_cero or salida_por_tiempo:
                if posicion == 1:
                    out_sl[i] = True
                else:
                    out_sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entrada_l[i]:
                out_el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_c[i]:
                out_ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(out_el, index=df_a.index)
    salidas_largo = pd.Series(out_sl, index=df_a.index)
    entradas_corto = pd.Series(out_ec, index=df_a.index)
    salidas_corto = pd.Series(out_sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto