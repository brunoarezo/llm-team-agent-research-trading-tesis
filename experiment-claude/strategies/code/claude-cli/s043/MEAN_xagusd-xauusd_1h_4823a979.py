import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (2, 20, "int"),
    "beta_fija": (0.4, 1.6, "float"),
    "lookback": (30, 300, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.5, "float"),
}


def indicators(df_a, df_b, n_ret, beta_fija, lookback, z_in, z_out):
    # df_a = xagusd (plata), df_b = xauusd (oro)
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index).ffill()

    ret_a = close_a.pct_change(n_ret)
    ret_b = close_b.pct_change(n_ret)

    # Desvío: retorno de la plata menos beta_fija veces el retorno del oro.
    desvio = ret_a - beta_fija * ret_b

    media = desvio.rolling(lookback).mean()
    sigma = desvio.rolling(lookback).std(ddof=0)
    sigma_safe = sigma.replace(0.0, np.nan)

    z = (desvio - media) / sigma_safe

    out = pd.DataFrame(index=close_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["desvio"] = desvio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["umbral_entrada"] = -z_in
    out["umbral_salida"] = -z_out
    return out


def generate_signals(df_a, df_b, n_ret, beta_fija, lookback, z_in, z_out):
    ind = indicators(df_a, df_b, n_ret, beta_fija, lookback, z_in, z_out)
    z = ind["z"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)  # nunca se usa: sin pata corta
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cond_entrada = z_valid & (z < -z_in)
    cond_salida_umbral = z_valid & (z > -z_out)

    en_posicion = False
    barras_en_posicion = 0

    z_vals = z.values
    valid_vals = z_valid.values
    entrada_vals = cond_entrada.values
    salida_umbral_vals = cond_salida_umbral.values

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)

    hold_max = lookback  # placeholder, se sobreescribe abajo si aplica

    for i in range(len(idx)):
        if not en_posicion:
            if entrada_vals[i]:
                entradas_largo_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = salida_umbral_vals[i] or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto