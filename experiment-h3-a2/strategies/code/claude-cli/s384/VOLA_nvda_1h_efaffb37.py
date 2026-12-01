import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tr_mult": (1.2, 3.0, "float"),
    "ma_trend": (20, 100, "int"),
    "norm_frac": (0.3, 0.8, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, tr_mult, ma_trend, norm_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    tr_sma50 = tr.rolling(50, min_periods=50).mean()

    returns = close.pct_change()
    std20 = returns.rolling(20, min_periods=20).std()

    ma = close.rolling(ma_trend, min_periods=ma_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_sma50"] = tr_sma50
    out["returns"] = returns
    out["std20"] = std20
    out["std20_lag5"] = std20.shift(5)
    out["ma_trend"] = ma
    out["ma_trend_lag20"] = ma.shift(20)
    out["is_down_bar"] = (close < open_).astype(int)
    out["close"] = close
    return out


def generate_signals(df, tr_mult, ma_trend, norm_frac, hold_max):
    ind = indicators(df, tr_mult, ma_trend, norm_frac, hold_max)

    true_range = ind["true_range"].shift(1)
    tr_sma50 = ind["tr_sma50"].shift(1)
    returns_down = ind["is_down_bar"].shift(1)
    close_shift = ind["close"].shift(1)
    ma_trend_shift = ind["ma_trend"].shift(1)
    ma_trend_lag20_shift = ind["ma_trend_lag20"].shift(1)
    std20_shift = ind["std20"].shift(1)
    std20_lag5_shift = ind["std20_lag5"].shift(1)

    shock = true_range > (tr_mult * tr_sma50)
    down_shock = returns_down > 0.5
    structure_up = (close_shift > ma_trend_shift) & (ma_trend_shift > ma_trend_lag20_shift)
    vol_peaked = std20_shift > std20_lag5_shift

    valid = (
        true_range.notna()
        & tr_sma50.notna()
        & ma_trend_shift.notna()
        & ma_trend_lag20_shift.notna()
        & std20_shift.notna()
        & std20_lag5_shift.notna()
    )

    entries = shock & down_shock & structure_up & vol_peaked & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    std20_vals = ind["std20"].values

    in_position = False
    bars_in_pos = 0
    entry_std = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                bars_in_pos = 0
                entry_std = std20_vals[i]
        else:
            bars_in_pos += 1
            current_std = std20_vals[i]
            normalized = (
                not np.isnan(current_std)
                and not np.isnan(entry_std)
                and current_std < norm_frac * entry_std
            )
            timed_out = bars_in_pos >= hold_max
            if normalized or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_std = np.nan
            # allow re-entry signals while in position to be ignored
            if in_position and i in entry_set and i != 0:
                pass

    # Prevent overlapping entries while already in a position
    entries_clean = pd.Series(False, index=df.index)
    exits_clean = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    entry_std = np.nan
    for i in range(n):
        if not in_pos:
            if entries.iloc[i]:
                entries_clean.iloc[i] = True
                in_pos = True
                bars_in_pos = 0
                entry_std = std20_vals[i]
        else:
            bars_in_pos += 1
            current_std = std20_vals[i]
            normalized = (
                not np.isnan(current_std)
                and not np.isnan(entry_std)
                and current_std < norm_frac * entry_std
            )
            timed_out = bars_in_pos >= hold_max
            if normalized or timed_out:
                exits_clean.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
                entry_std = np.nan

    return entries_clean, exits_clean