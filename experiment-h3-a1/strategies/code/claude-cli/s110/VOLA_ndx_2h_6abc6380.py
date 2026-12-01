import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "recup_pct": (0.35, 0.75, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr_mult": (0.2, 1.5, "float"),
}


def indicators(df, atr_n, exp_mult, recup_pct, hold_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    bar_range = (high - low).replace(0.0, np.nan)
    recup_frac = (close - low) / bar_range

    body_ok = close <= open_ * (1.0 + 0.001)
    range_expansion = tr >= exp_mult * atr_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["recup_frac"] = recup_frac
    out["range_expansion"] = range_expansion.astype(float)
    out["body_ok"] = body_ok.astype(float)
    out["signal_bar_high"] = high
    out["signal_bar_low"] = low

    return out


def generate_signals(df, atr_n, exp_mult, recup_pct, hold_bars, stop_atr_mult):
    ind = indicators(df, atr_n, exp_mult, recup_pct, hold_bars, stop_atr_mult)

    recup_ok = ind["recup_frac"] >= recup_pct
    signal_bar = (
        (ind["range_expansion"] == 1.0)
        & recup_ok
        & (ind["body_ok"] == 1.0)
        & ind["tr"].notna()
        & ind["atr_prev"].notna()
        & ind["recup_frac"].notna()
    )

    entries = signal_bar.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close[i] > target_high
            hit_stop = close[i] < stop_level
            time_exit = bars_held >= hold_bars

            if hit_target or hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            atr_i = atr_vals[i]
            if not np.isnan(atr_i):
                in_position = True
                entry_idx = i
                target_high = high[i]
                stop_level = low[i] - stop_atr_mult * atr_i
            else:
                entries_arr[i] = False

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final