import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (50, 300, "int"),
    "ma_short": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "range_mult": (1.0, 2.5, "float"),
}

# Barras máximas en posición (4h): ~30 barras = 5 días. Fijo, no es un
# parámetro libre porque no se optimiza en PARAM_SPACE.
HOLD_MAX_BARS = 30


def indicators(df, ma_long, ma_short, atr_n, drop_atr, range_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma_long_line = close.rolling(ma_long).mean()
    ma_short_line = close.rolling(ma_short).mean()

    bar_range = high - low
    avg_range = bar_range.rolling(atr_n).mean()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n).mean()

    bar_return = close - prev_close
    range_ratio = bar_range / avg_range
    close_position = (close - low) / (high - low)
    drop_threshold = drop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long_line
    out["ma_short"] = ma_short_line
    out["atr"] = atr
    out["avg_range"] = avg_range
    out["bar_return"] = bar_return
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, ma_long, ma_short, atr_n, drop_atr, range_mult):
    ind = indicators(df, ma_long, ma_short, atr_n, drop_atr, range_mult)
    close = df["close"]

    trend_up = close > ind["ma_long"]
    capitulation = (-ind["bar_return"]) > (drop_atr * ind["atr"])
    expansion = ind["bar_range"] > (range_mult * ind["avg_range"])
    low_close = ind["close_position"] <= 0.25

    raw_signal = trend_up & capitulation & expansion & low_close
    raw_signal = raw_signal.fillna(False).astype(bool)

    # Entrada en la apertura de la barra siguiente a la barra de capitulación
    # ya cerrada.
    entry_trigger = raw_signal.shift(1).fillna(False).astype(bool)

    recovery = (close > ind["ma_short"]).fillna(False).astype(bool)

    entry_arr = entry_trigger.to_numpy()
    recovery_arr = recovery.to_numpy()
    n = len(df)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if recovery_arr[i] or bars_held >= HOLD_MAX_BARS:
                exits_out[i] = True
                in_position = False

    entries = pd.Series(entries_out, index=df.index, dtype=bool)
    exits = pd.Series(exits_out, index=df.index, dtype=bool)
    return entries, exits