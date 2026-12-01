import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 200, "int"),
    "range_n": (10, 40, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, trend_n, range_n, range_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    bar_range = high - low
    avg_range = bar_range.rolling(range_n).mean()
    sma_exit = close.rolling(range_n).mean()
    range_pos = (close - low) / bar_range.replace(0, np.nan)
    range_threshold = range_mult * avg_range

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_threshold"] = range_threshold
    out["sma_exit"] = sma_exit
    out["range_pos"] = range_pos
    return out


def generate_signals(df, trend_n, range_n, range_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_n, range_n, range_mult, hold_bars)
    sma_trend = ind["sma_trend"]
    bar_range = ind["bar_range"]
    range_threshold = ind["range_threshold"]
    sma_exit = ind["sma_exit"]
    range_pos = ind["range_pos"]

    # Condiciones evaluadas sobre la barra que acaba de cerrar (capitulación
    # dentro de tendencia larga alcista intacta).
    cond_trend = close > sma_trend
    cond_bearish = close < open_
    cond_expansion = bar_range > range_threshold
    cond_lower_third = range_pos < (1.0 / 3.0)

    raw_signal = (cond_trend & cond_bearish & cond_expansion & cond_lower_third).fillna(False)

    # La entrada real ocurre en la apertura de la barra siguiente al cierre
    # que generó la señal -> desplazamos una barra hacia adelante (dato ya
    # conocido, no información futura).
    entry_trigger = raw_signal.shift(1).fillna(False)

    exit_price_cond = (close > sma_exit).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_trigger.values
    exit_vals = exit_price_cond.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                in_position = True
                bars_held = 0
                entries.iloc[i] = True
                continue
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False

    return entries, exits