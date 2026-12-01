import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k": (0.5, 3.0, "float"),
    "n_down": (2, 6, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k, n_down, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = ma - k * std

    # racha de cierres consecutivos a la baja (incluye la barra actual)
    is_down = (close < close.shift(1)).fillna(False)
    reset_groups = (~is_down).cumsum()
    down_streak = is_down.groupby(reset_groups).cumsum()

    vol_ma50 = volume.rolling(50).mean()
    vol_ratio = volume / vol_ma50

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["down_streak"] = down_streak.astype(float)
    out["vol_ma50"] = vol_ma50
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, ma_n, k, n_down, vol_mult, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k, n_down, vol_mult, hold_max)

    cond_price = close < ind["lower_band"]
    cond_down = ind["down_streak"] >= n_down
    cond_vol = ind["vol_ratio"] > vol_mult
    valid = ind["ma"].notna() & ind["vol_ma50"].notna()

    raw_entry = (cond_price & cond_down & cond_vol & valid).fillna(False).to_numpy()
    exit_ma = (close > ind["ma"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_ma[i] or bars_in_trade >= hold_max:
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