import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),
    "vol_k": (1.3, 3.5, "float"),
    "close_pct": (0.15, 0.55, "float"),
    "ma_n": (5, 40, "int"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, vol_win, vol_k, close_pct, ma_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_mean = volume.rolling(vol_win, min_periods=vol_win).mean()
    vol_ratio = volume / vol_mean

    bar_return = close - df["open"]

    rng = (high - low).replace(0, np.nan)
    close_to_low = close - low
    close_pos_ratio = close_to_low / rng  # 0 = cierre en el low, 1 = cierre en el high

    # mínimo previo de vol_win barras (sin incluir la barra actual)
    prev_min_low = low.shift(1).rolling(vol_win, min_periods=vol_win).min()
    new_cascade_low = low < prev_min_low

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_ratio"] = vol_ratio
    out["bar_return"] = bar_return
    out["close_pos_ratio"] = close_pos_ratio
    out["prev_min_low"] = prev_min_low
    out["new_cascade_low"] = new_cascade_low.astype(float)
    out["ma"] = ma
    return out


def generate_signals(df, vol_win, vol_k, close_pct, ma_n, max_hold):
    ind = indicators(df, vol_win, vol_k, close_pct, ma_n, max_hold)
    close = df["close"]

    vol_spike = ind["vol_ratio"] > vol_k
    negative_bar = ind["bar_return"] < 0
    lower_extreme = ind["close_pos_ratio"] < close_pct
    not_cascade = ~ind["new_cascade_low"].astype(bool)

    valid = ind["vol_ratio"].notna() & ind["close_pos_ratio"].notna() & ind["prev_min_low"].notna()

    entries = vol_spike & negative_bar & lower_extreme & not_cascade & valid
    entries = entries.fillna(False)

    ma = ind["ma"]
    exit_ma = (close > ma) & ma.notna()

    exits = pd.Series(False, index=df.index)
    bars_since_entry = None
    in_position = False
    hold_count = 0

    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            hold_count += 1
            if exit_ma_arr[i] or hold_count >= max_hold:
                exits_arr[i] = True
                in_position = False
                hold_count = 0
        if not in_position and entries_arr[i]:
            in_position = True
            hold_count = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits