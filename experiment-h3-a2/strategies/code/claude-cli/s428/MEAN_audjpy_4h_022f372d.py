import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mean_len": (15, 70, "int"),
    "z_entry": (0.5, 3.0, "float"),
    "z_exit": (0.0, 0.75, "float"),
    "trend_len": (80, 300, "int"),
    "max_hold": (4, 30, "int"),
}


def indicators(df, mean_len, z_entry, z_exit, trend_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mean = close.rolling(mean_len, min_periods=mean_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(mean_len, min_periods=mean_len).mean()

    # z: distancia normalizada por ATR, usando media y ATR de t-1 (sin lookahead)
    mean_prev = mean.shift(1)
    atr_prev = atr.shift(1)
    close_prev = close.shift(1)

    z = (close_prev - mean_prev) / atr_prev.replace(0, np.nan)

    trend_mean = close.rolling(trend_len, min_periods=trend_len).mean()
    trend_mean_prev = trend_mean.shift(1)

    ret3 = close_prev - close.shift(4)

    out = pd.DataFrame(
        {
            "close": close,
            "mean": mean,
            "atr": atr,
            "z": z,
            "trend_mean": trend_mean,
            "ret3": ret3,
            "close_prev": close_prev,
            "trend_mean_prev": trend_mean_prev,
            "atr_prev": atr_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mean_len, z_entry, z_exit, trend_len, max_hold):
    ind = indicators(df, mean_len, z_entry, z_exit, trend_len, max_hold)

    close = df["close"]
    z = ind["z"]
    close_prev = ind["close_prev"]
    trend_mean_prev = ind["trend_mean_prev"]
    ret3 = ind["ret3"]
    atr_prev = ind["atr_prev"]

    carry_alive = close_prev > trend_mean_prev
    sudden_drop = (ret3 < 0) & (ret3.abs() > atr_prev)
    sunk = z <= -z_entry

    entries = (sunk & carry_alive & sudden_drop).fillna(False)

    recovered = z >= -z_exit
    regime_break = close_prev < trend_mean_prev

    exits = (recovered | regime_break).fillna(False)

    # Salida por tiempo máximo en posición, sin usar información futura.
    entries_arr = entries.to_numpy()
    exits_raw = exits.to_numpy()
    n = len(df)
    final_exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exits_raw[i] or bars_in_pos >= max_hold:
                final_exits[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(final_exits, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits