import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (80, 300, "int"),
    "n_corto": (10, 50, "int"),
    "m_bars": (3, 15, "int"),
    "hold_max": (5, 60, "int"),
}

def indicators(df, n_largo, n_corto, m_bars, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    # mínimo de las últimas m_bars barras CERRADAS, incluyendo la actual
    rolling_min_m = close.rolling(m_bars).min()

    estructura_intacta = close > sma_largo
    debajo_sma_corto = close < sma_corto
    es_minimo_m = close <= rolling_min_m

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["rolling_min_m"] = rolling_min_m
    out["estructura_intacta"] = estructura_intacta.astype(float)
    out["debajo_sma_corto"] = debajo_sma_corto.astype(float)
    out["es_minimo_m"] = es_minimo_m.astype(float)
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_largo, n_corto, m_bars, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()
    rolling_min_m = close.rolling(m_bars).min()

    estructura_intacta = close > sma_largo
    debajo_sma_corto = close < sma_corto
    es_minimo_m = close <= rolling_min_m

    entry_cond = estructura_intacta & debajo_sma_corto & es_minimo_m
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_corto_vals = sma_corto.values
    sma_largo_vals = sma_largo.values
    entry_vals = entry_cond.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            salida_sma_corto = (not np.isnan(sma_corto_vals[i])) and close_vals[i] > sma_corto_vals[i]
            salida_rompe_largo = (not np.isnan(sma_largo_vals[i])) and close_vals[i] < sma_largo_vals[i]
            salida_tiempo = bars_in_trade >= hold_max

            if salida_sma_corto or salida_rompe_largo or salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits