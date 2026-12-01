import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_window": (10, 100, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "vol_mult": (0.5, 2.5, "float"),
    "exit_window": (5, 50, "int"),
    "hold_bars": (6, 60, "int"),
}


def indicators(df, breakout_window, atr_mult, vol_mult, exit_window, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = true_range.rolling(window=14, min_periods=14).mean()

    rolling_high_prev = high.shift(1).rolling(window=breakout_window, min_periods=breakout_window).max()
    rolling_low_prev = low.shift(1).rolling(window=exit_window, min_periods=exit_window).min()

    vol_avg = volume.rolling(window=50, min_periods=50).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_threshold"] = atr * atr_mult
    out["rolling_high_prev"] = rolling_high_prev
    out["rolling_low_prev"] = rolling_low_prev
    out["vol_avg"] = vol_avg
    out["vol_threshold"] = vol_avg * vol_mult
    out["volume"] = volume
    out["close"] = close

    return out


def generate_signals(df, breakout_window, atr_mult, vol_mult, exit_window, hold_bars):
    ind = indicators(df, breakout_window, atr_mult, vol_mult, exit_window, hold_bars)

    breakout_up = ind["close"] > ind["rolling_high_prev"]
    range_expansion = ind["true_range"] > ind["atr_threshold"]
    activity_confirm = ind["volume"] > ind["vol_threshold"]

    raw_signal = breakout_up & range_expansion & activity_confirm
    raw_signal = raw_signal.fillna(False)

    # Entrada en la apertura de la barra siguiente -> la señal de la barra
    # actual habilita la entrada en la próxima barra.
    entries = raw_signal.shift(1).fillna(False)

    channel_exit = ind["close"] < ind["rolling_low_prev"]
    channel_exit = channel_exit.fillna(False)

    exits = pd.Series(False, index=df.index)

    bars_in_trade = 0
    in_position = False
    entries_arr = entries.values
    channel_exit_arr = channel_exit.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if channel_exit_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits