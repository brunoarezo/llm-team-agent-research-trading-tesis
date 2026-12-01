import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "entry_hour_utc": (0, 12, "int"),
    "asia_drop_threshold": (0.0005, 0.01, "float"),
    "vol_ratio": (0.3, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
    "take_pct": (0.1, 0.95, "float"),
}

NY_CLOSE_HOUR_UTC = 21


def indicators(df, entry_hour_utc, asia_drop_threshold, vol_ratio, hold_bars, take_pct):
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    hours = df.index.hour

    # Mark the bar that represents the New York close (session boundary).
    ny_close_mask = pd.Series(hours == NY_CLOSE_HOUR_UTC, index=df.index)

    # Last known NY-close price, carried forward causally (no future data used).
    session_close = close.where(ny_close_mask).ffill()
    cum_return = close / session_close - 1.0

    # Session id increments at every NY close bar; cumulative volume within
    # the current (still open) overnight session, computed causally.
    session_id = ny_close_mask.cumsum()
    overnight_vol = volume.groupby(session_id).cumsum()

    entry_hour_mask = pd.Series(hours == entry_hour_utc, index=df.index)

    # Build the reference "typical overnight volume at this hour" using only
    # past occurrences of entry_hour_utc (rolling median, shifted by 1 so the
    # current session is excluded), then broadcast it back causally.
    vol_at_entry_hour = overnight_vol.where(entry_hour_mask)
    vol_at_entry_values = vol_at_entry_hour.dropna()
    median_roll = vol_at_entry_values.rolling(20, min_periods=5).median().shift(1)
    vol_median_ref = median_roll.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["cum_return_from_ny_close"] = cum_return
    out["overnight_cum_volume"] = overnight_vol
    out["overnight_vol_median_ref"] = vol_median_ref
    out["is_entry_hour"] = entry_hour_mask
    return out


def generate_signals(df, entry_hour_utc, asia_drop_threshold, vol_ratio, hold_bars, take_pct):
    ind = indicators(df, entry_hour_utc, asia_drop_threshold, vol_ratio, hold_bars, take_pct)

    close = df["close"].astype(float).values
    cum_return = ind["cum_return_from_ny_close"].values
    overnight_vol = ind["overnight_cum_volume"].values
    vol_median_ref = ind["overnight_vol_median_ref"].values
    is_entry_hour = ind["is_entry_hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars_i = int(hold_bars)

    i = 0
    while i < n:
        valid_ref = not math.isnan(vol_median_ref[i]) if vol_median_ref[i] is not None else False
        valid_ref = valid_ref and not np.isnan(vol_median_ref[i])
        cond_drop = (not np.isnan(cum_return[i])) and (cum_return[i] < -asia_drop_threshold)
        cond_vol = valid_ref and (overnight_vol[i] < vol_ratio * vol_median_ref[i])

        if is_entry_hour[i] and cond_drop and cond_vol:
            entries[i] = True
            entry_price = close[i]
            drop_mag = abs(cum_return[i])
            recovery_target = entry_price * (1.0 + take_pct * drop_mag)

            last_j = min(i + hold_bars_i, n - 1)
            exit_i = last_j
            for j in range(i + 1, last_j + 1):
                if close[j] >= recovery_target:
                    exit_i = j
                    break
            exits[exit_i] = True
            i = exit_i + 1
        else:
            i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits