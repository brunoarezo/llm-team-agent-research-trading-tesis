import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_vol, n_z, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    vol_a = ret_a.rolling(n_vol).std()
    vol_b = ret_b.rolling(n_vol).std()

    r = vol_b / vol_a

    media_r = r.rolling(n_z).mean()
    std_r = r.rolling(n_z).std()
    z_r = (r - media_r) / std_r

    cum_ret_a = close_a.pct_change(n_vol)
    cum_ret_b = close_b.pct_change(n_vol)

    out = pd.DataFrame(index=df_a.index)
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["r"] = r
    out["media_r"] = media_r
    out["std_r"] = std_r
    out["z_r"] = z_r
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    return out


def generate_signals(df_a, df_b, n_vol, n_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_vol, n_z, z_entrada, z_salida, hold_max)

    z_r = ind["z_r"]
    cum_ret_a = ind["cum_ret_a"]
    cum_ret_b = ind["cum_ret_b"]

    valid = z_r.notna() & cum_ret_a.notna() & cum_ret_b.notna()

    # df_a = xagusd, df_b = xauusd (según orden de "Instrumentos: xagusd, xauusd")
    # Spread barato: comprar xagusd / vender xauusd -> LARGO del spread
    entradas_largo = valid & (z_r > z_entrada) & (cum_ret_a < cum_ret_b)

    # Spread caro: comprar xauusd / vender xagusd -> CORTO del spread
    entradas_corto = valid & (z_r > z_entrada) & (cum_ret_a > cum_ret_b)

    # Asegurar exclusividad estricta (no deberían solaparse, pero por robustez)
    solape = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solape
    entradas_corto = entradas_corto & ~solape

    condicion_salida_z = z_r < z_salida

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    salida_z_arr = condicion_salida_z.fillna(False).values

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_final, index=idx)
    entradas_corto = pd.Series(entradas_corto_final, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto