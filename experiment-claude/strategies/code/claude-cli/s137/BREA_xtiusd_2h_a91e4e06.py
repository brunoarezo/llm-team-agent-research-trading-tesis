import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "contraccion_pct": (10.0, 50.0, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_canal, contraccion_pct, mult_vol, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n_canal = int(n_canal)
    n_salida = int(n_salida)

    donchian_high = high.rolling(n_canal).max()
    donchian_low = low.rolling(n_canal).min()

    w = (donchian_high - donchian_low) / close

    w_pct_rank = w.rolling(200).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    donchian_high_prev = donchian_high.shift(1)
    donchian_low_exit_prev = low.rolling(n_salida).min().shift(1)

    vol_media = volume.rolling(50).mean()
    vol_ratio = volume / vol_media

    contraccion = w_pct_rank < contraccion_pct
    contraccion_prev = contraccion.shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["w"] = w
    out["w_pct_rank"] = w_pct_rank
    out["contraccion"] = contraccion
    out["contraccion_prev"] = contraccion_prev
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_canal, contraccion_pct, mult_vol, n_salida, hold_max):
    ind = indicators(df, n_canal, contraccion_pct, mult_vol, n_salida, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    vol_expand = ind["vol_ratio"] > mult_vol
    contraccion_prev = ind["contraccion_prev"].fillna(False)

    entries = (breakout & vol_expand & contraccion_prev).fillna(False)

    exit_channel = (close < ind["donchian_low_exit_prev"]).fillna(False)

    n_entries = len(df)
    hold_max = int(hold_max)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(n_entries, dtype=bool)

    for i in range(n_entries):
        if in_position:
            bars_in_pos += 1
            if exit_channel_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits