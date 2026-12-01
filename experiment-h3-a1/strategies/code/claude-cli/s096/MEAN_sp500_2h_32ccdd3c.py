import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (50, 300, "int"),
    "n_band": (10, 60, "int"),
    "k_sd": (1.0, 3.0, "float"),
    "n_down": (2, 15, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_trend, n_band, k_sd, n_down, hold_max):
    close = df["close"]

    ma_trend = close.rolling(n_trend).mean()
    ma_band = close.rolling(n_band).mean()
    sd_band = close.rolling(n_band).std()
    lower_band = ma_band - k_sd * sd_band
    close_n_down_ago = close.shift(n_down)

    out = pd.DataFrame(
        {
            "ma_trend": ma_trend,
            "ma_band": ma_band,
            "sd_band": sd_band,
            "lower_band": lower_band,
            "close_n_down_ago": close_n_down_ago,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_trend, n_band, k_sd, n_down, hold_max):
    close = df["close"]
    ind = indicators(df, n_trend, n_band, k_sd, n_down, hold_max)

    trend_ok = close > ind["ma_trend"]
    below_band = close < ind["lower_band"]
    sustained_fall = close < ind["close_n_down_ago"]

    raw_entry = (trend_ok & below_band & sustained_fall).fillna(False).to_numpy()
    exit_cond = (close >= ind["ma_band"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_cond[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits