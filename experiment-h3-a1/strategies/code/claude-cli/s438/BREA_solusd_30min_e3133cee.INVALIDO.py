import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_high": (10, 60, "int"),
    "act_mult": (1.2, 4.0, "float"),
    "atr_len": (5, 30, "int"),
    "trail_atr": (1.0, 4.0, "float"),
    "max_hold": (8, 60, "int"),
}


def indicators(df, lookback_high, act_mult, atr_len, trail_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de las lookback_high barras ANTERIORES (excluye la barra actual)
    prior_high = high.shift(1).rolling(window=lookback_high, min_periods=lookback_high).max()

    # Volumen promedio de las lookback_high barras ANTERIORES (excluye la actual)
    avg_volume = volume.shift(1).rolling(window=lookback_high, min_periods=lookback_high).mean()

    # ATR (usando la barra actual, ya que se calcula al cierre de la barra)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    volume_ratio = volume / avg_volume

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["atr"] = atr
    out["close"] = close

    return out


def generate_signals(df, lookback_high, act_mult, atr_len, trail_atr, max_hold):
    ind = indicators(df, lookback_high, act_mult, atr_len, trail_atr, max_hold)

    close = df["close"]
    high = df["high"]

    breakout = close > ind["prior_high"]
    vol_spike = ind["volume_ratio"] > act_mult
    entry_signal = (breakout & vol_spike).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    high_vals = high.values
    atr_vals = ind["atr"].values
    entry_vals = entry_signal.values

    in_position = False
    bars_held = 0
    running_max = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            if high_vals[i] > running_max:
                running_max = high_vals[i]

            cur_atr = atr_vals[i]
            trail_stop = running_max - trail_atr * cur_atr if not math.isnan(cur_atr) else -np.inf

            exit_now = False
            if not math.isnan(cur_atr) and close_vals[i] <= trail_stop:
                exit_now = True
            elif bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                running_max = -np.inf
                continue

        if (not in_position) and entry_vals[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            running_max = high_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits