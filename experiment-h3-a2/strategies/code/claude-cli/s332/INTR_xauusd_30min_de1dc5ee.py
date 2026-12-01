import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_win": (5, 30, "int"),
    "comp_pct": (10.0, 50.0, "float"),
    "tick_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "hist_mult": (5, 15, "int"),
}


def indicators(df, comp_win, comp_pct, tick_mult, hold_bars, hist_mult):
    comp_win = int(comp_win)
    hist_mult = int(hist_mult)
    hold_bars = int(hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low)
    avg_range = rng.rolling(window=comp_win, min_periods=comp_win).mean()

    hist_win = comp_win * hist_mult
    range_pctile = avg_range.rolling(window=hist_win, min_periods=hist_win).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    is_compressed = (range_pctile <= comp_pct).astype(float)

    prior_high = high.shift(1).rolling(window=comp_win, min_periods=comp_win).max()
    prior_low_of_trigger = low  # placeholder for clarity, not used directly

    avg_vol = volume.shift(1).rolling(window=comp_win, min_periods=comp_win).mean()
    vol_ratio = volume / avg_vol

    breakout_up = (close > prior_high).astype(float)
    vol_expansion = (vol_ratio > tick_mult).astype(float)

    trigger = ((is_compressed > 0) & (breakout_up > 0) & (vol_expansion > 0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["avg_range"] = avg_range
    out["range_pctile"] = range_pctile
    out["is_compressed"] = is_compressed
    out["prior_high"] = prior_high
    out["avg_vol"] = avg_vol
    out["vol_ratio"] = vol_ratio
    out["breakout_up"] = breakout_up
    out["vol_expansion"] = vol_expansion
    out["trigger"] = trigger

    return out


def generate_signals(df, comp_win, comp_pct, tick_mult, hold_bars, hist_mult):
    comp_win = int(comp_win)
    hold_bars = int(hold_bars)

    ind = indicators(df, comp_win, comp_pct, tick_mult, hold_bars, hist_mult)
    trigger = ind["trigger"].fillna(0.0) > 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy(copy=True)
    low_vals = df["low"].to_numpy(copy=True)
    trigger_vals = trigger.to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                stop_level = np.nan
            continue

        # Entrada en la barra siguiente a la barra de disparo (trigger en i-1)
        if i > 0 and trigger_vals[i - 1]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0
            stop_level = low_vals[i - 1]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits