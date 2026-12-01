import pandas as pd
import numpy as np

PARAM_SPACE = {
    "band_window": (10, 60, "int"),
    "k_band": (1.0, 3.0, "float"),
    "atr_window": (5, 30, "int"),
    "k_exp": (1.0, 2.5, "float"),
    "close_pos_min": (0.2, 0.7, "float"),
}


def indicators(df, band_window, k_band, atr_window, k_exp, close_pos_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = close.rolling(band_window).mean()
    sd = close.rolling(band_window).std()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window).mean()
    atr_prev = atr.shift(1)

    lower_band = m - k_band * sd
    exp_threshold = k_exp * atr_prev

    eps = 1e-9
    close_pos = (close - low) / (high - low + eps)

    out = pd.DataFrame(index=df.index)
    out["mean"] = m
    out["std"] = sd
    out["lower_band"] = lower_band
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["exp_threshold"] = exp_threshold
    out["close_pos"] = close_pos
    return out


def generate_signals(df, band_window, k_band, atr_window, k_exp, close_pos_min):
    ind = indicators(
        df,
        band_window=band_window,
        k_band=k_band,
        atr_window=atr_window,
        k_exp=k_exp,
        close_pos_min=close_pos_min,
    )
    close = df["close"]

    below_band = close <= ind["lower_band"]
    expansion = ind["tr"] >= ind["exp_threshold"]
    rebounded = ind["close_pos"] > close_pos_min

    entries = (below_band & expansion & rebounded).fillna(False)

    hold_max = 40
    k_stop = 2.0

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    mean_arr = ind["mean"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            mean_hit = (not np.isnan(mean_arr[t])) and close_arr[t] >= mean_arr[t]
            stop_hit = (
                not np.isnan(entry_atr)
            ) and close_arr[t] <= entry_price - k_stop * entry_atr
            time_hit = bars_held >= hold_max

            if mean_hit or stop_hit or time_hit:
                exits_arr[t] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
                continue

        if (not in_position) and entries_arr[t] and not np.isnan(atr_arr[t]):
            in_position = True
            entry_price = close_arr[t]
            entry_atr = atr_arr[t]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & ~exits

    return entries, exits