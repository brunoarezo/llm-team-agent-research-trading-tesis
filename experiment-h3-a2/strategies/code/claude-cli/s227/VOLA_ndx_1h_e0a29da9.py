import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.2, 3.0, "float"),
    "close_frac": (0.3, 0.7, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, rango_mult, close_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low
    # media del rango de las atr_n barras PREVIAS (excluye la barra actual,
    # para no comparar la barra extrema contra un promedio inflado por ella misma)
    avg_rango = rango.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    # posición del cierre dentro del rango de la barra [0,1]
    denom = rango.replace(0, np.nan)
    close_pos = (close - low) / denom
    close_pos = close_pos.fillna(0.0)

    bar_return = close - open_

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["avg_rango"] = avg_rango
    out["rango_ratio"] = rango / avg_rango
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    return out


def generate_signals(df, atr_n, rango_mult, close_frac, hold_bars):
    ind = indicators(df, atr_n, rango_mult, close_frac, hold_bars)

    raw_entry = (
        (ind["rango"] > rango_mult * ind["avg_rango"])
        & (ind["close_pos"] > close_frac)
        & (ind["bar_return"] < 0)
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    close = df["close"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            take_profit = close[i] > entry_high
            time_stop = bars_held >= hold_bars
            if take_profit or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high[i]
                bars_held = 0

    return entries, exits