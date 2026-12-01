import pandas as pd

PARAM_SPACE = {
    "look_n": (10, 60, "int"),
    "wick_mult": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "trend_n": (20, 100, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, look_n, wick_mult, atr_n, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    prior_low_min = low.shift(1).rolling(look_n).min()
    prior_high_max = high.shift(1).rolling(look_n).max()
    trend_sma = close.rolling(trend_n).mean()
    wick_size = close - low
    wick_threshold = wick_mult * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "prior_low_min": prior_low_min,
            "prior_high_max": prior_high_max,
            "trend_sma": trend_sma,
            "wick_size": wick_size,
            "wick_threshold": wick_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, look_n, wick_mult, atr_n, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, look_n, wick_mult, atr_n, trend_n, hold_max)
    prior_low_min = ind["prior_low_min"]
    prior_high_max = ind["prior_high_max"]
    trend_sma = ind["trend_sma"]
    wick_size = ind["wick_size"]
    wick_threshold = ind["wick_threshold"]

    sweep = low < prior_low_min
    recovery = close > prior_low_min
    wick_ok = wick_size >= wick_threshold
    regime_ok = close > trend_sma

    raw_entries = (sweep & recovery & wick_ok & regime_ok).fillna(False)

    # Referencias congeladas en la barra de entrada, propagadas hacia
    # adelante de forma causal (ffill solo usa datos pasados).
    entry_low = low.where(raw_entries).ffill()
    entry_target = prior_high_max.where(raw_entries).ffill()

    entry_id = raw_entries.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount()
    has_entered = entry_id > 0

    stop_exit = has_entered & (close < entry_low)
    target_exit = has_entered & (close > entry_target)
    time_exit = has_entered & (bars_since_entry >= hold_max)

    exits = (stop_exit | target_exit | time_exit).fillna(False)

    entries = raw_entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits