import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "n_larga": (30, 150, "int"),
    "max_barras": (3, 20, "int"),
}


def indicators(df, n_vol, k_sigma, n_larga, max_barras):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(n_vol, min_periods=n_vol).std()
    umbral_shock = -k_sigma * vol

    shock = (ret < umbral_shock).astype(float)

    sma_larga = close.rolling(n_larga, min_periods=n_larga).mean()

    ret_prev = ret.shift(1)
    umbral_shock_prev = umbral_shock.shift(1)
    shock_prev = (ret_prev < umbral_shock_prev).astype(float)

    low_shock_prev = low.shift(1)
    estabilizacion = (low >= low_shock_prev).astype(float)
    vela_alcista = (close > open_).astype(float)
    close_prev_shock = close.shift(2)
    estructura_intacta = (close > sma_larga).astype(float)

    out = pd.DataFrame(index=df.index)
    out["retorno"] = ret
    out["volatilidad"] = vol
    out["umbral_shock"] = umbral_shock
    out["shock"] = shock
    out["shock_prev"] = shock_prev
    out["sma_larga"] = sma_larga
    out["low_shock_prev"] = low_shock_prev
    out["estabilizacion"] = estabilizacion
    out["vela_alcista"] = vela_alcista
    out["cierre_previo_shock"] = close_prev_shock
    out["estructura_intacta"] = estructura_intacta
    return out


def generate_signals(df, n_vol, k_sigma, n_larga, max_barras):
    ind = indicators(df, n_vol, k_sigma, n_larga, max_barras)
    close = df["close"]

    shock_prev = ind["shock_prev"] == 1.0
    estabilizacion = ind["estabilizacion"] == 1.0
    vela_alcista = ind["vela_alcista"] == 1.0
    estructura_intacta = ind["estructura_intacta"] == 1.0

    entries = shock_prev & estabilizacion & vela_alcista & estructura_intacta
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    low_shock_prev_vals = ind["low_shock_prev"].values
    close_prev_shock_vals = ind["cierre_previo_shock"].values
    close_vals = close.values

    for i in entry_idx:
        objetivo = close_prev_shock_vals[i]
        invalidacion = low_shock_prev_vals[i]
        limite = min(i + max_barras, n - 1)
        for j in range(i + 1, limite + 1):
            c = close_vals[j]
            if (not math.isnan(objetivo) and c >= objetivo) or \
               (not math.isnan(invalidacion) and c < invalidacion) or \
               (j == limite):
                exits.iloc[j] = True
                break

    return entries, exits