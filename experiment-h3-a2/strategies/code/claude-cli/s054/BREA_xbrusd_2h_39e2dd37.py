import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (40, 80, "int"),
    "exp_mult": (0.8, 2.0, "float"),
    "n_exit": (10, 35, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_donchian, exp_mult, n_exit, stop_atr):
    true_range = _true_range(df)
    atr20 = true_range.rolling(20, min_periods=20).mean()

    donchian_high_prev = df["high"].rolling(n_donchian, min_periods=n_donchian).max().shift(1)
    donchian_low_exit_prev = df["low"].rolling(n_exit, min_periods=n_exit).min().shift(1)

    range_expansion = true_range / atr20

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr20"] = atr20
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["range_expansion"] = range_expansion
    out["stop_atr_distance"] = atr20 * stop_atr
    return out


def generate_signals(df, n_donchian, exp_mult, n_exit, stop_atr):
    ind = indicators(df, n_donchian, exp_mult, n_exit, stop_atr)

    breakout = df["close"] > ind["donchian_high_prev"]
    expansion = ind["range_expansion"] > exp_mult
    entries = (breakout & expansion).fillna(False)

    exit_channel = (df["close"] < ind["donchian_low_exit_prev"]).fillna(False)

    atr20 = ind["atr20"]
    stop_distance = ind["stop_atr_distance"]

    entry_price = np.where(entries, df["close"], np.nan)
    entry_price = pd.Series(entry_price, index=df.index).ffill()

    in_position = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    current_entry_price = np.nan

    close_vals = df["close"].values
    entries_vals = entries.values
    exit_channel_vals = exit_channel.values
    stop_distance_vals = stop_distance.values
    exits_vals = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if position_open:
            stop_hit = False
            if not np.isnan(stop_distance_vals[i]):
                stop_hit = (current_entry_price - close_vals[i]) > stop_distance_vals[i]
            channel_hit = exit_channel_vals[i]
            if stop_hit or channel_hit:
                exits_vals[i] = True
                position_open = False
                current_entry_price = np.nan
        elif entries_vals[i]:
            position_open = True
            current_entry_price = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits