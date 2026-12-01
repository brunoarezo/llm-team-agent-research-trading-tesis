import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (0.9, 2.5, "float"),
    "close_pos": (0.5, 0.85, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, vol_mult, close_pos, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_n = int(donchian_n)
    salida_n = int(salida_n)

    prior_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    prior_low_exit = low.shift(1).rolling(salida_n, min_periods=salida_n).min()

    vol_ma = volume.rolling(donchian_n, min_periods=donchian_n).mean()
    vol_ratio = volume / vol_ma

    bar_range = high - low
    close_position = (close - low) / bar_range.replace(0, np.nan)

    breakout_level = prior_high
    exit_level = prior_low_exit

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = breakout_level
    out["prior_low_exit"] = exit_level
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["breakout_raw"] = close - breakout_level
    out["exit_raw"] = close - exit_level

    return out


def generate_signals(df, donchian_n, vol_mult, close_pos, salida_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, close_pos, salida_n, hold_max)

    close = df["close"]

    breakout_cond = close > ind["prior_high"]
    vol_cond = ind["vol_ratio"] > vol_mult
    close_pos_cond = ind["close_position"] > close_pos

    raw_entry = (breakout_cond & vol_cond & close_pos_cond).fillna(False)
    raw_exit_channel = (close < ind["prior_low_exit"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    hold_max_int = int(hold_max)

    entries_arr = raw_entry.to_numpy()
    exit_channel_arr = raw_exit_channel.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_channel_arr[i] or bars_in_pos >= hold_max_int:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits