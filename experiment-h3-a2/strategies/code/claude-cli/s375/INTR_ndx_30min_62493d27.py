import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13.0, 16.0, "float"),
    "k_debil": (0.2, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "mult_calma": (1.0, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_entrada, k_debil, n_atr, mult_calma, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    long_window = int(max(n_atr * 5, 20))
    atr_median_long = atr.rolling(window=long_window, min_periods=long_window).median()
    calm_ratio = atr / atr_median_long

    bar_move = close - open_
    atr_safe = atr.replace(0, np.nan)
    move_vs_atr = bar_move / atr_safe

    hour_frac_vals = df.index.hour.to_numpy(copy=True).astype(float) + \
        df.index.minute.to_numpy(copy=True).astype(float) / 60.0
    hour_frac = pd.Series(hour_frac_vals, index=df.index)

    time_match = pd.Series(
        np.isclose(hour_frac.to_numpy(copy=True), hora_entrada, atol=0.26).astype(float),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_median_long": atr_median_long,
            "calm_ratio": calm_ratio,
            "bar_move": bar_move,
            "move_vs_atr": move_vs_atr,
            "hour_frac": hour_frac,
            "time_match": time_match,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, k_debil, n_atr, mult_calma, hold_bars):
    ind = indicators(df, hora_entrada, k_debil, n_atr, mult_calma, hold_bars)
    n = len(df)

    close = np.array(df["close"].to_numpy(), copy=True, dtype=float)
    low = np.array(df["low"].to_numpy(), copy=True, dtype=float)

    date_vals = np.array([ts.date() for ts in df.index])
    is_new_day = np.zeros(n, dtype=bool)
    if n > 1:
        is_new_day[1:] = date_vals[1:] != date_vals[:-1]

    time_match = np.array(ind["time_match"].to_numpy(), copy=True) > 0.5
    bar_move = np.array(ind["bar_move"].to_numpy(), copy=True, dtype=float)
    atr = np.array(ind["atr"].to_numpy(), copy=True, dtype=float)
    calm_ratio = np.array(ind["calm_ratio"].to_numpy(), copy=True, dtype=float)

    valid = ~np.isnan(atr) & ~np.isnan(calm_ratio)
    weak = np.where(valid, bar_move < (-k_debil * atr), False)
    calm = np.where(valid, calm_ratio <= mult_calma, False)

    entry_signal = time_match & weak & calm & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            hit_stop = close[i] < stop_level
            reached_hold = (i - entry_idx) >= hold_bars
            session_cap = bool(is_new_day[i]) and i > entry_idx
            if hit_stop or reached_hold or session_cap:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_level = -np.inf
            continue

        if entry_signal[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            atr_i = atr[i] if not np.isnan(atr[i]) else 0.0
            stop_level = low[i] - k_debil * atr_i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s