import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (10, 35, "int"),
    "j": (1, 4, "int"),
    "dmin": (0.8, 3.0, "float"),
    "f": (0.25, 0.85, "float"),
    "hold_max": (5, 18, "int"),
}


def indicators(df, w, j, dmin, f, hold_max):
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
    atr14 = tr.rolling(14, min_periods=14).mean()

    peak = high.rolling(w, min_periods=w).max()
    depth = (peak - close) / close

    prev_close_min = close.shift(1).rolling(w - 1, min_periods=w - 1).min()
    new_close_low = close < prev_close_min

    vol_window = volume.rolling(w, min_periods=w)
    vol_rank_desc = vol_window.apply(
        lambda x: (x.iloc[-1] < x).sum() + 1, raw=False
    )
    high_volume = vol_rank_desc <= j

    depth_threshold = dmin * atr14 / close
    magnitude_ok = depth >= depth_threshold

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["peak"] = peak
    out["depth"] = depth
    out["prev_close_min"] = prev_close_min
    out["new_close_low"] = new_close_low.astype(float)
    out["vol_rank_desc"] = vol_rank_desc
    out["high_volume"] = high_volume.astype(float)
    out["depth_threshold"] = depth_threshold
    out["magnitude_ok"] = magnitude_ok.astype(float)
    return out


def generate_signals(df, w, j, dmin, f, hold_max):
    close = df["close"]
    ind = indicators(df, w, j, dmin, f, hold_max)

    not_midnight = df.index.to_series().dt.hour.values != 0
    not_midnight = pd.Series(not_midnight, index=df.index)

    raw_entry = (
        (ind["new_close_low"] > 0.5)
        & (ind["high_volume"] > 0.5)
        & (ind["magnitude_ok"] > 0.5)
        & not_midnight
        & ind["atr14"].notna()
        & ind["depth"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    operable = not_midnight.values
    close_vals = close.values
    atr_vals = ind["atr14"].values
    depth_vals = ind["depth"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_close = np.nan
    entry_depth = np.nan
    entry_atr = np.nan
    hold_count = 0

    for i in range(n):
        if not operable[i]:
            # no se opera en esta barra; si hay posición abierta, no cuenta para hold
            continue

        if in_position:
            hold_count += 1
            target = entry_close * (1 + f * entry_depth)
            stop = entry_close * (1 - 1.5 * entry_atr / entry_close)
            c = close_vals[i]
            hit_target = c >= target
            hit_stop = c <= stop
            hit_time = hold_count >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_close = np.nan
                entry_depth = np.nan
                entry_atr = np.nan
                hold_count = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_close = close_vals[i]
                entry_depth = depth_vals[i]
                entry_atr = atr_vals[i]
                hold_count = 0

    return entries, exits