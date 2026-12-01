import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 40, "int"),
    "umbral_atr": (0.3, 2.0, "float"),
    "recovery_pct": (0.3, 0.95, "float"),
    "stop_atr_mult": (0.5, 2.5, "float"),
    "session_bars": (4, 16, "int"),
}


def _night_features(df, lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    openp = df["open"]
    hour = df.index.hour

    open_21 = openp.shift(3)
    close_23 = close.shift(1)
    pre_close = close.shift(4)

    night_move = close_23 - open_21
    night_high = high.rolling(3).max().shift(1)
    night_low = low.rolling(3).min().shift(1)
    night_range = night_high - night_low

    night_tr = pd.concat(
        [
            night_range,
            (night_high - pre_close).abs(),
            (night_low - pre_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    mask_open = hour == 0

    atr_night = pd.Series(np.nan, index=df.index)
    range_median = pd.Series(np.nan, index=df.index)

    sub_idx = df.index[mask_open]
    sub_tr = night_tr.loc[sub_idx]
    sub_range = night_range.loc[sub_idx]

    atr_night.loc[sub_idx] = sub_tr.rolling(lookback, min_periods=5).mean().shift(1)
    range_median.loc[sub_idx] = sub_range.rolling(lookback, min_periods=5).median().shift(1)

    return mask_open, night_move, night_range, atr_night, range_median


def indicators(df, lookback, umbral_atr, recovery_pct, stop_atr_mult, session_bars):
    mask_open, night_move, night_range, atr_night, range_median = _night_features(
        df, lookback
    )

    out = pd.DataFrame(index=df.index)
    out["night_move"] = night_move.where(mask_open)
    out["night_range"] = night_range.where(mask_open)
    out["atr_night"] = atr_night
    out["range_median"] = range_median
    out["excess_ratio"] = (night_move.abs() / atr_night).where(mask_open)
    return out


def generate_signals(df, lookback, umbral_atr, recovery_pct, stop_atr_mult, session_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    mask_open, night_move, night_range, atr_night, range_median = _night_features(
        df, lookback
    )

    cond = (
        mask_open
        & (night_move < 0)
        & (night_move.abs() > umbral_atr * atr_night)
        & (night_range > range_median)
    )
    cond = cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(cond.values)[0]

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    move_vals = night_move.values
    atr_vals = atr_night.values

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue

        entry_price = close_vals[pos]
        move = move_vals[pos]
        atrv = atr_vals[pos]
        if not np.isfinite(atrv) or not np.isfinite(move):
            continue

        target = entry_price + recovery_pct * abs(move)
        stop = entry_price - stop_atr_mult * atrv
        end_pos = min(pos + session_bars, n - 1)

        exit_pos = end_pos
        for j in range(pos + 1, end_pos + 1):
            if high_vals[j] >= target or low_vals[j] <= stop:
                exit_pos = j
                break

        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits