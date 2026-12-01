import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weak_thr": (-0.05, -0.002, "float"),
    "range_thr": (0.6, 2.5, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_pct": (0.005, 0.05, "float"),
}

_HIST_WINDOW = 60


def _core(df):
    day_key = df.index.normalize()

    day_open = df.groupby(day_key)["open"].transform("first")
    bar_pos = df.groupby(day_key).cumcount()
    day_size = df.groupby(day_key)["close"].transform("size")

    # Cumulative high/low WITHIN the current day only -> causal (no future bars used)
    cum_high = df.groupby(day_key)["high"].cummax()
    cum_low = df.groupby(day_key)["low"].cummin()

    ret_running = df["close"] / day_open - 1.0
    range_running = (cum_high - cum_low) / day_open

    # Daily (fully closed) range ratio, used only through a lagged rolling median
    daily = df.groupby(day_key).agg(d_open=("open", "first"),
                                     d_high=("high", "max"),
                                     d_low=("low", "min"))
    daily["day_range_ratio"] = (daily["d_high"] - daily["d_low"]) / daily["d_open"]
    # shift(1) guarantees the median for "today" only uses PAST completed days
    daily["hist_median"] = (daily["day_range_ratio"]
                             .shift(1)
                             .rolling(_HIST_WINDOW, min_periods=20)
                             .median())

    hist_median_mapped = day_key.map(daily["hist_median"])
    hist_median_mapped = pd.Series(hist_median_mapped, index=df.index)

    is_penultimate = bar_pos == (day_size - 2)

    return {
        "day_key": day_key,
        "day_open": day_open,
        "bar_pos": bar_pos,
        "day_size": day_size,
        "ret_running": ret_running,
        "range_running": range_running,
        "hist_median": hist_median_mapped,
        "is_penultimate": is_penultimate,
    }


def indicators(df, weak_thr, range_thr, hold_bars, stop_pct):
    c = _core(df)
    range_ratio_norm = c["range_running"] / c["hist_median"]

    out = pd.DataFrame(index=df.index)
    out["ret_running"] = c["ret_running"]
    out["range_running"] = c["range_running"]
    out["hist_median_range_ratio"] = c["hist_median"]
    out["range_ratio_norm"] = range_ratio_norm
    out["is_penultimate_bar"] = c["is_penultimate"].astype(float)
    out["bar_pos_in_day"] = c["bar_pos"].astype(float)
    return out


def generate_signals(df, weak_thr, range_thr, hold_bars, stop_pct):
    c = _core(df)
    ret_running = c["ret_running"]
    range_running = c["range_running"]
    hist_median = c["hist_median"]
    is_penultimate = c["is_penultimate"]
    day_key = c["day_key"]

    range_ratio_norm = range_running / hist_median

    entries = (
        is_penultimate
        & hist_median.notna()
        & (ret_running <= weak_thr)
        & (range_ratio_norm >= range_thr)
    ).fillna(False)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    positions = np.arange(n)

    # Map each day -> sorted array of integer row-positions belonging to it
    day_to_positions = {}
    for d, g in pd.Series(positions, index=df.index).groupby(day_key, sort=True):
        day_to_positions[d] = g.values

    day_list = list(day_to_positions.keys())
    day_index_map = {d: i for i, d in enumerate(day_list)}

    close_vals = df["close"].values
    open_vals = df["open"].values

    entry_positions = np.where(entries.values)[0]

    for epos in entry_positions:
        d = day_key[epos]
        i = day_index_map[d]
        if i + 1 >= len(day_list):
            continue  # no next session available -> cannot express the exit rule
        positions_next = day_to_positions[day_list[i + 1]]
        if len(positions_next) == 0:
            continue

        first_next_pos = positions_next[0]
        entry_price = close_vals[epos]
        open_next = open_vals[first_next_pos]

        if open_next <= entry_price * (1.0 - stop_pct):
            # Gap-down emergency exit: forced to close on the first bar available
            exit_pos = first_next_pos
        else:
            target_idx = hold_bars - 1
            if target_idx < len(positions_next):
                exit_pos = positions_next[target_idx]
            else:
                exit_pos = positions_next[-1]

        exits.iloc[exit_pos] = True

    return entries, exits