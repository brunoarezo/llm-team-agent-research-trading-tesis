import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 250, "int"),
    "entry_z": (1.0, 2.5, "float"),
    "exit_z": (0.0, 0.5, "float"),
    "max_hold_bars": (3, 14, "int"),
    "skip_open_bars": (1, 2, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, skip_open_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    idx = idx.sort_values()

    log_a = np.log(close_a.loc[idx])
    log_b = np.log(close_b.loc[idx])

    spread = log_a - log_b
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    day = pd.Series(idx.date, index=idx)
    bar_in_day = day.groupby(day).cumcount() if hasattr(day.groupby(day), "cumcount") else None

    bar_num = pd.Series(range(len(idx)), index=idx)
    day_group = bar_num.groupby(day)
    bar_in_day = day_group.transform(lambda s: range(len(s)))

    is_last_bar_of_day = day != day.shift(-1)
    is_last_bar_of_day = pd.Series(
        [d != (day.iloc[i + 1] if i + 1 < len(day) else None) for i, d in enumerate(day)],
        index=idx,
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["bar_in_day"] = bar_in_day.values
    out["is_last_bar_of_day"] = is_last_bar_of_day.values

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, skip_open_bars):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold_bars, skip_open_bars)

    idx = ind.index
    z = ind["zscore"]
    bar_in_day = ind["bar_in_day"]
    is_last_bar = ind["is_last_bar_of_day"]

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    z_vals = z.values
    bars_in_day_vals = bar_in_day.values
    last_bar_vals = is_last_bar.values

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)
        after_open = bars_in_day_vals[i] >= skip_open_bars

        # Determine forced exit conditions for an open position FIRST,
        # so a same-bar reversal always closes before it could open the
        # opposite side.
        if position == 1:
            bars_held += 1
            close_long = False
            if valid and abs(zi) <= exit_z:
                close_long = True
            elif bars_held >= max_hold_bars:
                close_long = True
            elif last_bar_vals[i]:
                close_long = True
            # also force close if signal would flip to the opposite extreme
            elif valid and zi >= entry_z:
                close_long = True
            if close_long:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            close_short = False
            if valid and abs(zi) <= exit_z:
                close_short = True
            elif bars_held >= max_hold_bars:
                close_short = True
            elif last_bar_vals[i]:
                close_short = True
            elif valid and zi <= -entry_z:
                close_short = True
            if close_short:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

        # Only consider new entries if currently flat (after processing any
        # exit above, on the same bar).
        if position == 0 and valid and after_open and not last_bar_vals[i]:
            if zi <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short