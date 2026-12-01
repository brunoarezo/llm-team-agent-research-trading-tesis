import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_mult": (1.0, 1.8, "float"),
    "n_fall": (4, 10, "int"),
    "exit_frac": (0.4, 1.2, "float"),
}


def indicators(df, v_mult, n_fall, exit_frac):
    close = df["close"]
    volume = df["volume"]

    close_shift_nfall = close.shift(n_fall)
    r_fall = close / close_shift_nfall - 1.0

    vmean = volume.rolling(window=n_fall).mean()
    vref = volume.rolling(window=500, min_periods=100).median()

    participation_ratio = vmean / vref
    fade_ratio = volume / vmean

    out = pd.DataFrame(index=df.index)
    out["r_fall"] = r_fall
    out["vmean"] = vmean
    out["vref"] = vref
    out["participation_ratio"] = participation_ratio
    out["fade_ratio"] = fade_ratio
    out["close_at_fall_start"] = close_shift_nfall
    return out


def generate_signals(df, v_mult, n_fall, exit_frac):
    close = df["close"]
    ind = indicators(df, v_mult, n_fall, exit_frac)

    r_fall = ind["r_fall"]
    participation_ratio = ind["participation_ratio"]
    fade_ratio = ind["fade_ratio"]

    cond_fall = r_fall <= -0.008
    cond_participation = participation_ratio >= v_mult
    cond_fade = fade_ratio < 1.0

    hour = pd.Series(df.index, index=df.index).dt.hour
    not_last_bar_of_day = hour != 20

    raw_entry = cond_fall & cond_participation & cond_fade & not_last_bar_of_day
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_at_fall_start = ind["close_at_fall_start"]

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan
    bars_held = 0
    pending_entry_target = np.nan
    pending_entry_from_signal_bar = -1

    n = len(df)
    close_vals = close.values
    raw_entry_vals = raw_entry.values
    close_at_fall_start_vals = close_at_fall_start.values
    close_at_signal_vals = close_vals

    for i in range(n):
        if not in_position and pending_entry_from_signal_bar >= 0 and pending_entry_from_signal_bar == i - 1:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            fall_amount = pending_entry_target
            target_price = entry_price + exit_frac * fall_amount
            stop_price = entry_price * 0.985
            bars_held = 0
            pending_entry_from_signal_bar = -1
        elif not in_position and pending_entry_from_signal_bar >= 0:
            pending_entry_from_signal_bar = -1

        if in_position:
            bars_held += 1
            c = close_vals[i]
            hit_target = c >= target_price
            hit_stop = c <= stop_price
            hit_time = bars_held >= 12

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                stop_price = np.nan
                bars_held = 0
                continue

        if not in_position and pending_entry_from_signal_bar < 0 and raw_entry_vals[i]:
            fall_start_price = close_at_fall_start_vals[i]
            signal_close = close_at_signal_vals[i]
            fall_amount = fall_start_price - signal_close
            if not np.isnan(fall_amount):
                pending_entry_target = fall_amount
                pending_entry_from_signal_bar = i

    return entries, exits