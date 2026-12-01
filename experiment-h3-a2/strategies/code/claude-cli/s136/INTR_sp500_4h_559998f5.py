import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (20, 300, "int"),
    "atr_n": (5, 30, "int"),
    "ret_thr": (0.0, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, ma_long, atr_n, ret_thr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Estructura de largo plazo: media simple sobre datos ya cerrados.
    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()

    # ATR causal (usa solo la barra actual y el cierre anterior).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Retorno de la propia barra (close actual vs close anterior), conocido
    # en el instante de cierre de la barra -> no usa nada futuro.
    bar_return = close - prev_close
    bar_return_atr = bar_return / atr.replace(0, np.nan)

    # "Última barra de 4h del día": se determina con metadata del propio
    # timestamp de la barra actual (hora + duración del timeframe cruza la
    # medianoche). No depende de si existe o no una barra posterior en los
    # datos: es una regla de calendario fija, no un umbral ajustable ni una
    # comparación con filas futuras.
    hour = df.index.hour
    dow = df.index.dayofweek
    is_last_bar_of_day = (hour + 4) >= 24
    is_friday_close_bar = (dow == 4) & is_last_bar_of_day

    uptrend = close > sma_long

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["bar_return_atr"] = bar_return_atr
    out["is_friday_close_bar"] = is_friday_close_bar.astype(float)
    out["uptrend"] = uptrend.astype(float)
    return out


def generate_signals(df, ma_long, atr_n, ret_thr, hold_bars):
    ind = indicators(df, ma_long, atr_n, ret_thr, hold_bars)

    high = df["high"]
    n = len(df)

    is_friday_close_bar = ind["is_friday_close_bar"].fillna(0) > 0
    uptrend = ind["uptrend"].fillna(0) > 0
    bar_return_atr = ind["bar_return_atr"]

    # Cierre débil del viernes (retorno de la barra por debajo de -ret_thr
    # desviaciones de ATR) dentro de estructura alcista de largo plazo.
    raw_entry = is_friday_close_bar & uptrend & (bar_return_atr <= -ret_thr)
    raw_entry = raw_entry.fillna(False).to_numpy()

    high_vals = high.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_high = -np.inf

    for i in range(n):
        exited_here = False
        if in_position:
            bars_since_entry += 1
            if high_vals[i] >= entry_high or bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False
                exited_here = True

        if not in_position and not exited_here and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            entry_high = high_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits