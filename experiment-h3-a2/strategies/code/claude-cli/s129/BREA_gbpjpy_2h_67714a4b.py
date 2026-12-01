import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "norm_n": (20, 120, "int"),
    "compress_mult": (0.5, 1.5, "float"),
    "canal_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, norm_n, compress_mult, canal_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(norm_n, min_periods=norm_n).median()
    compression = (atr < (compress_mult * atr_median)).astype(float)

    canal_n_exit = max(2, canal_n // 2)
    # shift(1) antes del rolling para excluir la barra actual del canal
    upper_channel = high.shift(1).rolling(canal_n, min_periods=canal_n).max()
    lower_channel = low.shift(1).rolling(canal_n_exit, min_periods=canal_n_exit).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_median": atr_median,
            "compression": compression,
            "upper_channel": upper_channel,
            "lower_channel": lower_channel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, norm_n, compress_mult, canal_n, hold_max):
    ind = indicators(df, atr_n, norm_n, compress_mult, canal_n, hold_max)

    close = df["close"]
    compression_prev = ind["compression"].shift(1).fillna(0.0) > 0.5

    breakout_raw = ((close > ind["upper_channel"]) & compression_prev).fillna(False)

    n = len(df)
    breakout_vals = breakout_raw.to_numpy(copy=True)
    close_vals = close.to_numpy(copy=True)
    lower_vals = ind["lower_channel"].to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            lower_i = lower_vals[i]
            exit_channel = (not np.isnan(lower_i)) and (close_vals[i] < lower_i)
            exit_time = bars_held >= hold_max
            if exit_channel or exit_time:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
            continue

        if breakout_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits