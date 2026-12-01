import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (20, 150, "int"),
    "vol_quantile": (0.3, 0.8, "float"),
    "min_hold_bars": (4, 36, "int"),
    "atr_stop_mult": (2.0, 8.0, "float"),
}


def indicators(df, vol_lookback, vol_quantile, min_hold_bars, atr_stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Cuantil de referencia sobre una ventana larga (500 barras) de la propia
    # volatilidad realizada. Se usa sin desplazar aqui; el desplazamiento para
    # evitar look-ahead se aplica en generate_signals.
    vol_threshold = realized_vol.rolling(
        window=500, min_periods=max(vol_lookback * 2, 50)
    ).quantile(vol_quantile)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=50, min_periods=50).mean()

    out = pd.DataFrame(
        {
            "realized_vol": realized_vol,
            "vol_threshold": vol_threshold,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, vol_quantile, min_hold_bars, atr_stop_mult):
    ind = indicators(df, vol_lookback, vol_quantile, min_hold_bars, atr_stop_mult)
    close = df["close"]

    # Solo informacion cerrada hasta la barra anterior: todo lo que se usa
    # para decidir en la barra i proviene de shift(1).
    vol_lagged = ind["realized_vol"].shift(1)
    threshold_lagged = ind["vol_threshold"].shift(1)
    atr_lagged = ind["atr"].shift(1)

    low_vol = (vol_lagged < threshold_lagged).fillna(False)
    high_vol = (vol_lagged > threshold_lagged).fillna(False)

    close_vals = close.values
    atr_vals = atr_lagged.values
    low_vol_vals = low_vol.values
    high_vol_vals = high_vol.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position = False
    entry_price = np.nan
    entry_bar = -1

    for i in range(n):
        if not position:
            if low_vol_vals[i]:
                entries[i] = True
                position = True
                entry_price = close_vals[i]
                entry_bar = i
        else:
            bars_held = i - entry_bar
            atr_i = atr_vals[i]
            stop_hit = False
            if not math.isnan(atr_i):
                stop_hit = close_vals[i] < (entry_price - atr_stop_mult * atr_i)

            vol_exit = high_vol_vals[i] and bars_held >= min_hold_bars

            if stop_hit or vol_exit:
                exits[i] = True
                position = False
                entry_price = np.nan
                entry_bar = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s