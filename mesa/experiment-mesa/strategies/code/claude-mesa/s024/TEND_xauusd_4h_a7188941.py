import pandas as pd
import numpy as np

PARAM_SPACE = {
    "f_win": (4, 14, "int"),
    "s_win": (20, 80, "int"),
    "slope_atr": (0.05, 0.70, "float"),
    "atr_n": (20, 140, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, f_win, s_win, slope_atr, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    f_ma = close.rolling(window=f_win, min_periods=f_win).mean()
    s_ma = close.rolling(window=s_win, min_periods=s_win).mean()

    tr_range = (high - low) / close
    atr = tr_range.rolling(window=atr_n, min_periods=atr_n).mean()

    f_ma_shift = f_ma.shift(f_win)
    slope = (f_ma - f_ma_shift) / (close * f_win)

    slope_threshold = slope_atr * atr

    cross_up = (f_ma > s_ma) & (f_ma.shift(1) <= s_ma.shift(1))

    out = pd.DataFrame(index=df.index)
    out["f_ma"] = f_ma
    out["s_ma"] = s_ma
    out["atr"] = atr
    out["slope"] = slope
    out["slope_threshold"] = slope_threshold
    out["cross_up"] = cross_up
    out["above"] = f_ma > s_ma
    return out


def generate_signals(df, f_win, s_win, slope_atr, atr_n, hold_bars):
    ind = indicators(df, f_win, s_win, slope_atr, atr_n, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cross_up = ind["cross_up"].to_numpy()
    slope = ind["slope"].to_numpy()
    slope_threshold = ind["slope_threshold"].to_numpy()
    above = ind["above"].to_numpy()

    valid = (
        ~np.isnan(slope)
        & ~np.isnan(slope_threshold)
        & ~np.isnan(ind["f_ma"].to_numpy())
        & ~np.isnan(ind["s_ma"].to_numpy())
    )

    hours = df.index.hour if hasattr(df.index, "hour") else np.full(n, -1)

    hard_cap = 24
    hold = min(int(hold_bars), hard_cap)

    last_entry_idx = -10
    in_position = False
    position_entry_idx = None
    position_exit_idx = None

    i = 0
    while i < n:
        if not in_position:
            candidate = (
                valid[i]
                and cross_up[i]
                and slope[i] >= slope_threshold[i]
                and (i - last_entry_idx) > 6
            )
            entry_idx = None
            if candidate:
                if hours[i] == 0:
                    # defer to next bar (04:00), only if still above
                    j = i + 1
                    if j < n and valid[j] and above[j]:
                        entry_idx = j
                else:
                    entry_idx = i

            if entry_idx is not None:
                entries.iloc[entry_idx] = True
                in_position = True
                position_entry_idx = entry_idx
                last_entry_idx = entry_idx

                # Determine exit index: earliest of (entry_idx + hold) or
                # first bar after entry where f_ma < s_ma, but evaluated
                # starting from the bar after entry.
                planned_exit = entry_idx + hold
                if planned_exit > n - 1:
                    planned_exit = n - 1

                early_exit = None
                for k in range(entry_idx + 1, min(entry_idx + hold, n - 1) + 1):
                    if valid[k] and not above[k]:
                        early_exit = k
                        break

                if early_exit is not None:
                    exit_idx = early_exit
                else:
                    exit_idx = planned_exit

                # Hora 00:00 rule for exit bar
                if exit_idx < n and hours[exit_idx] == 0 and exit_idx + 1 < n:
                    exit_idx = exit_idx + 1

                if exit_idx >= n:
                    exit_idx = n - 1

                position_exit_idx = exit_idx
                i = entry_idx + 1
                continue
        i += 1

    if in_position and position_exit_idx is not None:
        exits.iloc[position_exit_idx] = True

    # General mechanism for all positions opened in the loop above:
    # re-run to mark exits for every position, not only the last one tracked.
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    last_entry_idx = -10
    in_position = False
    i = 0
    while i < n:
        if not in_position:
            candidate = (
                valid[i]
                and cross_up[i]
                and slope[i] >= slope_threshold[i]
                and (i - last_entry_idx) > 6
            )
            entry_idx = None
            if candidate:
                if hours[i] == 0:
                    j = i + 1
                    if j < n and valid[j] and above[j]:
                        entry_idx = j
                else:
                    entry_idx = i

            if entry_idx is not None:
                entries.iloc[entry_idx] = True
                last_entry_idx = entry_idx
                in_position = True

                planned_exit = min(entry_idx + hold, n - 1)

                early_exit = None
                for k in range(entry_idx + 1, min(entry_idx + hold, n - 1) + 1):
                    if valid[k] and not above[k]:
                        early_exit = k
                        break

                exit_idx = early_exit if early_exit is not None else planned_exit

                if exit_idx < n and hours[exit_idx] == 0 and exit_idx + 1 < n:
                    exit_idx = exit_idx + 1
                if exit_idx >= n:
                    exit_idx = n - 1

                exits.iloc[exit_idx] = True
                in_position = False
                i = exit_idx + 1
                continue
        i += 1

    return entries, exits