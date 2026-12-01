import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (15, 50, "int"),
    "compresion_pct": (0.05, 0.30, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "atr_mult": (1.5, 5.0, "float"),
    "atr_n": (10, 35, "int"),
}


def indicators(df, donchian_n, compresion_pct, vol_mult, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.rolling(donchian_n).max()
    donchian_low = low.rolling(donchian_n).min()
    width = (donchian_high - donchian_low) / close

    width_rank = width.rolling(250).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    prev_donchian_high = donchian_high.shift(1)

    vol_avg = volume.rolling(30).mean()
    vol_ratio = volume / vol_avg

    prev_high = high.shift(1)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    highest_high_running = high.cummax()
    chandelier_stop = highest_high_running - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["width"] = width
    out["width_rank"] = width_rank
    out["prev_donchian_high"] = prev_donchian_high
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["chandelier_stop"] = chandelier_stop

    return out


def generate_signals(df, donchian_n, compresion_pct, vol_mult, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    ind = indicators(df, donchian_n, compresion_pct, vol_mult, atr_n, atr_mult)

    is_compressed = ind["width_rank"] <= compresion_pct
    is_compressed_prev = is_compressed.shift(1).fillna(False)

    breakout = close > ind["prev_donchian_high"]
    high_volume = volume > (vol_mult * ind["vol_avg"])

    entries = (is_compressed_prev & breakout & high_volume).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if high_arr[i] > highest_since_entry:
                highest_since_entry = high_arr[i]

            stop_level = highest_since_entry - atr_mult * atr_arr[i]
            hit_stop = (not np.isnan(stop_level)) and (high_arr[i] >= stop_level) and (df["low"].to_numpy()[i] <= stop_level or df["close"].to_numpy()[i] <= stop_level)
            hit_time = bars_in_position >= 60

            if df["close"].to_numpy()[i] <= stop_level or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                highest_since_entry = -np.inf
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0
            highest_since_entry = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits