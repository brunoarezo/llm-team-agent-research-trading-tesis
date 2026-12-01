import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 20, "int"),          # barras del retorno acumulado
    "n_vent": (20, 150, "int"),       # ventana para media/desv del z-score
    "z_caida": (1.0, 3.0, "float"),   # umbral de caida anomala en sp500
    "z_oro_max": (-1.5, 1.5, "float"),# techo de z_gold para "no confirma miedo"
    "hold_max": (5, 60, "int"),       # barras maximas en posicion
}


def indicators(df_a, df_b, n_ret, n_vent, z_caida, z_oro_max, hold_max):
    # df_a = sp500, df_b = xauusd (filtro)
    b = df_b.reindex(df_a.index).ffill()

    close_a = df_a["close"].astype(float)
    high_a = df_a["high"].astype(float)
    low_a = df_a["low"].astype(float)
    close_b = b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_spx = log_a - log_a.shift(n_ret)
    r_gold = log_b - log_b.shift(n_ret)

    media_spx = r_spx.rolling(n_vent).mean()
    desv_spx = r_spx.rolling(n_vent).std()
    media_gold = r_gold.rolling(n_vent).mean()
    desv_gold = r_gold.rolling(n_vent).std()

    z_spx = (r_spx - media_spx) / desv_spx
    z_gold = (r_gold - media_gold) / desv_gold

    prev_low = low_a.shift(1)
    prev_high = high_a.shift(1)
    prev_close = close_a.shift(1)
    rango_prev = prev_high - prev_low
    pct_estab = 0.3
    holgura_prev = prev_close - prev_low - pct_estab * rango_prev

    out = pd.DataFrame(index=df_a.index)
    out["r_spx"] = r_spx
    out["z_spx"] = z_spx
    out["r_gold"] = r_gold
    out["z_gold"] = z_gold
    out["holgura_prev"] = holgura_prev
    out["z_caida_umbral"] = float(z_caida)
    out["z_oro_max_umbral"] = float(z_oro_max)
    out["hold_max_barras"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, n_ret, n_vent, z_caida, z_oro_max, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_vent, z_caida, z_oro_max, hold_max)

    z_spx = ind["z_spx"].to_numpy()
    z_gold = ind["z_gold"].to_numpy()
    holgura_prev = ind["holgura_prev"].to_numpy()

    entry_ok = (z_spx < -z_caida) & (z_gold < z_oro_max) & (holgura_prev > 0)
    entry_ok = np.where(np.isnan(z_spx) | np.isnan(z_gold) | np.isnan(holgura_prev), False, entry_ok)

    n = len(df_a)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1

    for i in range(n):
        if in_pos:
            barras_en_pos = i - entry_i
            zs = z_spx[i]
            zg = z_gold[i]
            salir_por_recuperacion = (not np.isnan(zs)) and (zs > 0.0)
            salir_por_confirmacion = (not np.isnan(zg)) and (zg > z_oro_max)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_recuperacion or salir_por_confirmacion or salir_por_tiempo:
                salidas_largo[i] = True
                in_pos = False
                entry_i = -1
        else:
            if entry_ok[i]:
                entradas_largo[i] = True
                in_pos = True
                entry_i = i

    entradas_largo_s = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo_s = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto_s = pd.Series(False, index=df_a.index)
    salidas_corto_s = pd.Series(False, index=df_a.index)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s