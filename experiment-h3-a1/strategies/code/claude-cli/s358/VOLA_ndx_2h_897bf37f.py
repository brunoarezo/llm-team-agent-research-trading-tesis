import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "mult_rango": (1.3, 3.0, "float"),
    "pct_panico": (0.15, 0.5, "float"),
    "n_tendencia": (20, 100, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_rango, mult_rango, pct_panico, n_tendencia, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_medio = rango.rolling(n_rango).mean()
    rango_rel = rango / rango_medio

    pos_cierre = (close - low) / rango.replace(0, np.nan)

    sma_tendencia = close.rolling(n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["rango_rel"] = rango_rel
    out["pos_cierre"] = pos_cierre
    out["sma_tendencia"] = sma_tendencia
    return out


def generate_signals(df, n_rango, mult_rango, pct_panico, n_tendencia, hold_bars):
    ind = indicators(df, n_rango, mult_rango, pct_panico, n_tendencia, hold_bars)

    high = df["high"]
    close = df["close"]

    rango_rel_prev = ind["rango_rel"].shift(1)
    pos_cierre_prev = ind["pos_cierre"].shift(1)
    high_prev = high.shift(1)
    sma_prev = ind["sma_tendencia"].shift(1)

    condicion_rango = rango_rel_prev > mult_rango
    condicion_panico = pos_cierre_prev < pct_panico
    condicion_tendencia = close > sma_prev

    entries = (
        condicion_rango
        & condicion_panico
        & condicion_tendencia
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high_prev.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        objetivo = high_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if not np.isnan(objetivo) and close_arr[j] > objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits