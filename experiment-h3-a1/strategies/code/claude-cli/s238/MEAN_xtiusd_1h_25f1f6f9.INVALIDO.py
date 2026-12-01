import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "close_pos_thr": (0.4, 0.7, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, k_atr, vol_n, close_pos_thr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low
    # ATR calculado con barras estrictamente previas (excluye la barra actual)
    atr = bar_range.rolling(atr_n).mean().shift(1)

    body_drop = open_ - close

    # Máximo de volumen de las vol_n barras previas, sin incluir la actual
    vol_prev_max = volume.rolling(vol_n).max().shift(1)

    range_ = (high - low).replace(0, np.nan)
    close_pos = (close - low) / range_

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["body_drop"] = body_drop
    out["drop_threshold"] = k_atr * atr
    out["vol_prev_max"] = vol_prev_max
    out["volume"] = volume
    out["close_pos"] = close_pos
    out["close_pos_thr"] = close_pos_thr
    out["hold_max"] = hold_max
    return out


def generate_signals(df, atr_n, k_atr, vol_n, close_pos_thr, hold_max):
    ind = indicators(df, atr_n, k_atr, vol_n, close_pos_thr, hold_max)
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    cond_a = (close < open_) & (ind["body_drop"] > ind["drop_threshold"])
    cond_b = volume > ind["vol_prev_max"]
    cond_c = ind["close_pos"] > close_pos_thr

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    high_arr = high.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    atr_arr = ind["atr"].to_numpy(dtype=float)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            take_profit = close_arr[i] > entry_high
            stop_loss = (
                not np.isnan(entry_atr)
                and close_arr[i] < (entry_low - 0.5 * entry_atr)
            )
            time_exit = bars_in_trade >= hold_max

            if take_profit or stop_loss or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_high = high_arr[i]
            entry_low = low_arr[i]
            entry_atr = atr_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits