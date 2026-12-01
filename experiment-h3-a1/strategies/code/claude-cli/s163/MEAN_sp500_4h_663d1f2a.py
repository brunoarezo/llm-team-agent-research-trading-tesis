import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cola_max": (0.05, 0.5, "float"),
    "k_rango": (1.0, 3.0, "float"),
    "n_rango": (10, 60, "int"),
    "n_tendencia": (10, 100, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, cola_max, k_rango, n_rango, n_tendencia, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    range_hl = high - low
    range_hc = (high - prev_close).abs()
    range_lc = (low - prev_close).abs()
    rango_verdadero = pd.concat([range_hl, range_hc, range_lc], axis=1).max(axis=1)

    denom = high - low
    posicion_cierre = pd.Series(
        np.where(denom > 0, (close - low) / denom, np.nan),
        index=df.index,
    )

    # mediana calculada solo con barras estrictamente anteriores (sin la actual)
    mediana_rango = rango_verdadero.rolling(n_rango, min_periods=n_rango).median().shift(1)

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(
        {
            "posicion_cierre": posicion_cierre,
            "rango_verdadero": rango_verdadero,
            "mediana_rango": mediana_rango,
            "sma_tendencia": sma_tendencia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, cola_max, k_rango, n_rango, n_tendencia, hold_max):
    ind = indicators(df, cola_max, k_rango, n_rango, n_tendencia, hold_max)

    posicion_cierre = ind["posicion_cierre"]
    rango_verdadero = ind["rango_verdadero"]
    mediana_rango = ind["mediana_rango"]
    sma_tendencia = ind["sma_tendencia"]
    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_cola = posicion_cierre < cola_max
    cond_rango_ancho = rango_verdadero > (k_rango * mediana_rango)
    cond_tendencia = close > sma_tendencia

    cond_entry_cruda = (cond_cola & cond_rango_ancho & cond_tendencia).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    entry_bar = -1
    signal_high = np.nan
    signal_low = np.nan
    signal_mediana = np.nan

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    cond_vals = cond_entry_cruda.to_numpy()

    for i in range(1, n):
        if in_position:
            bars_held = i - entry_bar
            stop_nivel = signal_low - (k_rango * signal_mediana)

            if close_vals[i] < stop_nivel:
                exits.iat[i] = True
                in_position = False
            elif close_vals[i] > signal_high:
                exits.iat[i] = True
                in_position = False
            elif bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
        else:
            if cond_vals[i - 1]:
                entries.iat[i] = True
                in_position = True
                entry_bar = i
                signal_high = high_vals[i - 1]
                signal_low = low_vals[i - 1]
                signal_mediana = mediana_rango.iat[i - 1]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits