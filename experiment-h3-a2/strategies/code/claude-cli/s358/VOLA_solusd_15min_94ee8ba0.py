import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "k_range": (1.3, 3.5, "float"),
    "entry_window": (3, 15, "int"),
    "vol_mult": (0.6, 1.1, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, vol_window, k_range, entry_window, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango_rel = (high - low) / close
    rango_rel_ma = rango_rel.rolling(vol_window, min_periods=vol_window).mean()
    vol_ma = volume.rolling(vol_window, min_periods=vol_window).mean()

    is_down = close < open_
    is_shock = (rango_rel > k_range * rango_rel_ma) & is_down

    # bars since the most recent shock (0 on the shock bar itself, NaN if none seen yet)
    shock_idx = pd.Series(np.where(is_shock, np.arange(len(df)), np.nan), index=df.index)
    shock_idx_ffill = shock_idx.ffill()
    bars_pos = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_shock = bars_pos - shock_idx_ffill

    # close of the bar right before the shock bar (the pre-liquidation reference level)
    close_pre_shock = close.shift(1).where(is_shock).ffill()

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["rango_rel_ma"] = rango_rel_ma
    out["vol_ma"] = vol_ma
    out["is_shock"] = is_shock
    out["bars_since_shock"] = bars_since_shock
    out["close_pre_shock"] = close_pre_shock
    return out


def generate_signals(df, vol_window, k_range, entry_window, vol_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, vol_window, k_range, entry_window, vol_mult, hold_bars)
    bars_since_shock = ind["bars_since_shock"]
    vol_ma = ind["vol_ma"]
    close_pre_shock = ind["close_pre_shock"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Volume collapse condition: current tick activity below its moving average
    low_vol = volume < vol_mult * vol_ma
    # Selling pressure exhausted: close no longer printing new lows vs prior bar
    no_new_low = close >= close.shift(1)

    in_window = (bars_since_shock >= 1) & (bars_since_shock <= entry_window)
    candidate = in_window & low_vol & no_new_low & vol_ma.notna() & close_pre_shock.notna()

    # Only take the FIRST qualifying bar within each shock's entry window.
    # Identify shock "episode" id via cumulative count of shocks seen so far.
    shock_id = ind["is_shock"].cumsum()
    shock_id = shock_id.where(bars_since_shock.notna())

    taken_mask = np.zeros(n, dtype=bool)
    in_position = False
    entry_pos = -1
    entry_shock_id_val = None

    close_vals = close.values
    close_pre_shock_vals = close_pre_shock.values
    candidate_vals = candidate.values
    shock_id_vals = shock_id.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    taken_for_shock = set()

    for i in range(n):
        if in_position:
            bars_held = i - entry_pos
            recovered = (not np.isnan(close_pre_shock_vals[i])) and (close_vals[i] >= close_pre_shock_vals[i])
            if bars_held >= hold_bars or recovered:
                exits_arr[i] = True
                in_position = False
                entry_pos = -1
                entry_shock_id_val = None
            continue

        if candidate_vals[i]:
            sid = shock_id_vals[i]
            if not np.isnan(sid) and sid not in taken_for_shock:
                entries_arr[i] = True
                taken_for_shock.add(sid)
                in_position = True
                entry_pos = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits