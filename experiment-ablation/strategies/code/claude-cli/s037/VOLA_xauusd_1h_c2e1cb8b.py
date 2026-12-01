import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 20, "int"),
    "compression_percentile": (10.0, 40.0, "float"),
    "breakout_window": (10, 40, "int"),
    "volume_mult": (1.1, 2.5, "float"),
    "atr_stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, atr_window, compression_percentile, breakout_window, volume_mult, atr_stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    percentile_window = 250
    q = compression_percentile / 100.0
    compression_threshold = atr_short.rolling(
        window=percentile_window, min_periods=max(30, atr_window)
    ).quantile(q)

    rolling_high_prev = high.rolling(window=breakout_window, min_periods=breakout_window).max().shift(1)
    volume_ma_prev = volume.rolling(window=breakout_window, min_periods=breakout_window).mean().shift(1)

    exit_ma_window = 10
    ma_exit = close.rolling(window=exit_ma_window, min_periods=exit_ma_window).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_short
    out["compression_threshold"] = compression_threshold
    out["rolling_high_prev"] = rolling_high_prev
    out["volume_ma_prev"] = volume_ma_prev
    out["ma_exit"] = ma_exit
    out["is_compressed"] = (atr_short < compression_threshold).astype(float)
    out["volume_ratio"] = volume / volume_ma_prev
    return out


def generate_signals(df, atr_window, compression_percentile, breakout_window, volume_mult, atr_stop_mult):
    ind = indicators(df, atr_window, compression_percentile, breakout_window, volume_mult, atr_stop_mult)
    close = df["close"]
    volume = df["volume"]

    compressed = ind["atr_short"] < ind["compression_threshold"]
    breakout = close > ind["rolling_high_prev"]
    volume_confirm = volume > (volume_mult * ind["volume_ma_prev"])

    entries = (compressed & breakout & volume_confirm).fillna(False)

    n = len(df)
    close_arr = close.values
    ma_exit_arr = ind["ma_exit"].values
    atr_arr = ind["atr_short"].values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)
    time_exit_bars = 48

    in_position = False
    highest_close = -np.inf
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                highest_close = close_arr[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if close_arr[i] > highest_close:
                highest_close = close_arr[i]

            ma_val = ma_exit_arr[i]
            atr_val = atr_arr[i]

            cond_ma = (not np.isnan(ma_val)) and (close_arr[i] < ma_val)
            cond_trail = (not np.isnan(atr_val)) and (
                close_arr[i] < (highest_close - atr_stop_mult * atr_val)
            )
            cond_time = bars_in_trade >= time_exit_bars

            if cond_ma or cond_trail or cond_time:
                exits_arr[i] = True
                in_position = False
                highest_close = -np.inf
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits