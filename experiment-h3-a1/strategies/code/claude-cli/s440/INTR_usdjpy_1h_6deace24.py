import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour_utc": (0, 23, "int"),
    "hold_bars": (1, 6, "int"),
    "prior_run_cap": (0.002, 0.03, "float"),
    "take_pct": (0.001, 0.01, "float"),
}


def _gotobi_day_mask(index):
    days = pd.Series(index.day, index=index)
    return days.isin([5, 10, 15, 20, 25, 30])


def indicators(df, entry_hour_utc, hold_bars, prior_run_cap, take_pct):
    close = df["close"]

    prior_return = close.pct_change(periods=24)

    hour = pd.Series(df.index.hour, index=df.index)
    is_gotobi_day = _gotobi_day_mask(df.index)
    is_entry_hour = hour == entry_hour_utc

    out = pd.DataFrame(index=df.index)
    out["prior_return_24h"] = prior_return
    out["is_gotobi_day"] = is_gotobi_day.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["prior_run_cap_level"] = prior_run_cap
    out["take_pct_level"] = take_pct
    return out


def generate_signals(df, entry_hour_utc, hold_bars, prior_run_cap, take_pct):
    close = df["close"]
    n = len(df)

    hour = pd.Series(df.index.hour, index=df.index)
    is_gotobi_day = _gotobi_day_mask(df.index)
    is_entry_hour = hour == entry_hour_utc

    prior_return = close.pct_change(periods=24)
    run_ok = prior_return.abs() <= prior_run_cap

    entries = is_gotobi_day & is_entry_hour & run_ok.fillna(False)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()

    for pos in entry_positions:
        entry_price = close_vals[pos]
        target_price = entry_price * (1.0 + take_pct)
        time_exit_pos = pos + hold_bars
        exit_pos = min(time_exit_pos, n - 1)

        early_exit_pos = None
        scan_end = min(time_exit_pos, n - 1)
        for j in range(pos + 1, scan_end + 1):
            if close_vals[j] >= target_price:
                early_exit_pos = j
                break

        final_pos = early_exit_pos if early_exit_pos is not None else exit_pos
        exits.iloc[final_pos] = True

    return entries, exits