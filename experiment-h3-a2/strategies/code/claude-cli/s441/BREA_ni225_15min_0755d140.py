import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "compression_q": (0.15, 0.6, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "trail_mult": (1.0, 4.0, "float"),
}


def indicators(df, lookback, compression_q, vol_mult, trail_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(lookback, min_periods=lookback).mean()
    atr_ratio = atr / close

    compression_rank = atr_ratio.rolling(1000, min_periods=lookback).apply(
        lambda s: (s < s.iloc[-1]).sum() / len(s), raw=False
    )

    rolling_high_prev = high.rolling(lookback, min_periods=lookback).max().shift(1)

    vol_median_prev = volume.rolling(lookback, min_periods=lookback).median().shift(1)
    vol_ratio = volume / vol_median_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["compression_rank"] = compression_rank
    out["rolling_high_prev"] = rolling_high_prev
    out["vol_ratio"] = vol_ratio
    out["breakout"] = close > rolling_high_prev
    out["is_compressed"] = compression_rank <= compression_q
    out["participation_ok"] = vol_ratio >= vol_mult
    return out


def generate_signals(df, lookback, compression_q, vol_mult, trail_mult):
    ind = indicators(df, lookback, compression_q, vol_mult, trail_mult)

    close = df["close"]
    atr = ind["atr"]
    breakout_level = ind["rolling_high_prev"]

    entry_signal = (
        ind["is_compressed"]
        & ind["breakout"]
        & ind["participation_ok"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_breakout_level = np.nan
    max_close_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entry_sig_vals = entry_signal.values
    breakout_level_vals = breakout_level.values

    for i in range(n):
        if in_position:
            c = close_vals[i]
            a = atr_vals[i]

            if c > max_close_since_entry or np.isnan(max_close_since_entry):
                max_close_since_entry = c

            trail_stop = (
                (max_close_since_entry - trail_mult * a)
                if not np.isnan(a)
                else np.nan
            )

            exit_now = False
            if not np.isnan(trail_stop) and c < trail_stop:
                exit_now = True
            if not np.isnan(entry_breakout_level) and c < entry_breakout_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_breakout_level = np.nan
                max_close_since_entry = np.nan
        else:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_breakout_level = breakout_level_vals[i]
                max_close_since_entry = close_vals[i]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits