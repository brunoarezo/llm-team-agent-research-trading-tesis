import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_start": (0, 4, "int"),
    "asia_end": (5, 8, "int"),
    "rango_max": (0.5, 2.5, "float"),
    "stop_k": (0.1, 1.5, "float"),
    "london_end": (14, 20, "int"),
}


def _session_range(df, asia_start, asia_end):
    hour = df.index.hour
    in_asia = (hour >= asia_start) & (hour < asia_end)
    day = df.index.normalize()

    asia_high_raw = df["high"].where(in_asia)
    asia_low_raw = df["low"].where(in_asia)

    grp_high = asia_high_raw.groupby(day).cummax()
    grp_low = asia_low_raw.groupby(day).cummin()

    asia_high = grp_high.groupby(day).ffill()
    asia_low = grp_low.groupby(day).ffill()

    return asia_high, asia_low, day, hour


def indicators(df, asia_start, asia_end, rango_max, stop_k, london_end):
    asia_high, asia_low, day, hour = _session_range(df, asia_start, asia_end)

    asia_range = asia_high - asia_low

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_15m = tr.rolling(20, min_periods=20).mean()
    atr_4h_equiv = atr_15m * 4.0

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / bar_range

    range_compressed = asia_range < (rango_max * atr_4h_equiv)

    out = pd.DataFrame(
        {
            "asia_high": asia_high,
            "asia_low": asia_low,
            "asia_range": asia_range,
            "atr_4h_equiv": atr_4h_equiv,
            "close_position": close_position,
            "range_compressed": range_compressed.astype(float),
            "hour": hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, asia_start, asia_end, rango_max, stop_k, london_end):
    ind = indicators(df, asia_start, asia_end, rango_max, stop_k, london_end)

    hour = df.index.hour
    day = df.index.normalize()

    asia_high = ind["asia_high"]
    asia_range = ind["asia_range"]
    range_compressed = ind["range_compressed"] > 0.5
    close_position = ind["close_position"]

    entry_window = (hour >= asia_end) & (hour < asia_end + 4)

    breakout = df["close"] > asia_high
    strong_close = close_position >= (2.0 / 3.0)

    valid_data = asia_high.notna() & asia_range.notna() & close_position.notna()

    raw_entry = (
        entry_window
        & breakout
        & range_compressed
        & strong_close
        & valid_data
        & (asia_range > 0)
    )

    already_entered_today = raw_entry.groupby(day).cumsum().shift(1).fillna(0) > 0
    entries = raw_entry & (~already_entered_today)

    stop_level = asia_high - stop_k * asia_range
    stop_hit = df["close"] < stop_level

    time_exit = hour >= london_end

    entries_active = entries.groupby(day).cumsum().shift(1).fillna(0) > 0
    exits = (stop_hit | time_exit) & entries_active

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits