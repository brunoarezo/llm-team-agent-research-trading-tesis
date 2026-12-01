import pandas as pd

PARAM_SPACE = {
    "fast": (5, 30, "int"),
    "slow": (20, 100, "int"),
    "slope_n": (2, 20, "int"),
    "trail_n": (5, 50, "int"),
}


def indicators(df, fast, slow, slope_n, trail_n):
    ma_fast = df["close"].rolling(fast).mean()
    ma_slow = df["close"].rolling(slow).mean()
    slope = ma_slow - ma_slow.shift(slope_n)
    trailing_low = df["low"].rolling(trail_n).min().shift(1)

    out = pd.DataFrame(
        {
            "ma_fast": ma_fast,
            "ma_slow": ma_slow,
            "slope": slope,
            "trailing_low": trailing_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast, slow, slope_n, trail_n):
    ind = indicators(df, fast, slow, slope_n, trail_n)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    slope = ind["slope"]
    trailing_low = ind["trailing_low"]

    ma_fast_prev = ma_fast.shift(1)
    ma_slow_prev = ma_slow.shift(1)

    cross_up = (ma_fast > ma_slow) & (ma_fast_prev <= ma_slow_prev)
    cross_down = (ma_fast < ma_slow) & (ma_fast_prev >= ma_slow_prev)

    entries = cross_up & (slope > 0)
    exits = cross_down | (df["close"] < trailing_low)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits