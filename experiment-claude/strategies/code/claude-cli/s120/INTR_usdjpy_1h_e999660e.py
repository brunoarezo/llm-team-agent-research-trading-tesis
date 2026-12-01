import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_rollover": (18, 23, "int"),
    "atr_n": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_rollover, atr_n, k_sigma, hold_bars):
    open_ = df["open"]
    close = df["close"]

    ret = (close - open_) / open_

    sigma = ret.rolling(window=atr_n, min_periods=atr_n).std()
    sigma = sigma.shift(1)

    es_rollover = (df.index.hour == hora_rollover)

    umbral_neg = -k_sigma * sigma

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret
    out["sigma_ret"] = sigma
    out["umbral_neg"] = umbral_neg
    out["es_rollover"] = es_rollover.astype(float)
    out["open_rollover"] = open_.where(es_rollover)
    return out


def generate_signals(df, hora_rollover, atr_n, k_sigma, hold_bars):
    ind = indicators(df, hora_rollover, atr_n, k_sigma, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret = ind["ret_barra"].to_numpy()
    umbral_neg = ind["umbral_neg"].to_numpy()
    es_rollover = ind["es_rollover"].to_numpy().astype(bool)
    sigma = ind["sigma_ret"].to_numpy()
    open_vals = df["open"].to_numpy()
    close_vals = df["close"].to_numpy()

    en = np.zeros(n, dtype=bool)
    ex = np.zeros(n, dtype=bool)

    posicion_abierta = False
    barras_desde_entrada = 0
    open_referencia = np.nan

    for i in range(n):
        if posicion_abierta:
            barras_desde_entrada += 1
            recupera_open = close_vals[i] >= open_referencia
            stop_tiempo = barras_desde_entrada >= hold_bars
            if recupera_open or stop_tiempo:
                ex[i] = True
                posicion_abierta = False
                barras_desde_entrada = 0
                open_referencia = np.nan
            continue

        if not es_rollover[i]:
            continue
        if np.isnan(sigma[i]) or np.isnan(umbral_neg[i]):
            continue

        condicion_desplazamiento = ret[i] < umbral_neg[i]
        if condicion_desplazamiento:
            en[i] = True
            posicion_abierta = True
            barras_desde_entrada = 0
            open_referencia = open_vals[i]

    entries[:] = en
    exits[:] = ex
    return entries, exits