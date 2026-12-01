import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "break_mult": (0.05, 0.75, "float"),
    "trail_k": (1.0, 5.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()
    return atr


def indicators(df, atr_n, comp_pct, break_mult, trail_k, hold_max):
    atr = _atr(df, atr_n)

    # Percentil rolling de ATR sobre las ultimas 250 barras (solo pasado + actual)
    window = 250
    min_p = max(atr_n, 20)
    atr_percentile_rank = atr.rolling(window=window, min_periods=min_p).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    # Maximo de las atr_n barras previas, excluyendo la actual
    prior_high = df["high"].rolling(window=atr_n, min_periods=atr_n).max().shift(1)

    breakout_distance = df["close"] - prior_high
    breakout_threshold = break_mult * atr

    compression_active = atr_percentile_rank < comp_pct

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile_rank"] = atr_percentile_rank
    out["prior_high"] = prior_high
    out["breakout_distance"] = breakout_distance
    out["breakout_threshold"] = breakout_threshold
    out["compression_active"] = compression_active.astype(float)
    return out


def generate_signals(df, atr_n, comp_pct, break_mult, trail_k, hold_max):
    ind = indicators(df, atr_n, comp_pct, break_mult, trail_k, hold_max)

    atr = ind["atr"]
    compression_active = ind["compression_active"] > 0.5
    breakout_ok = ind["breakout_distance"] > ind["breakout_threshold"]

    valid = atr.notna() & ind["atr_percentile_rank"].notna() & ind["prior_high"].notna()

    raw_entry = (compression_active & breakout_ok & valid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_max = np.nan
    close = df["close"].values
    high = df["high"].values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                running_max = high[i]
        else:
            running_max = max(running_max, high[i])
            bars_held = i - entry_idx
            current_atr = atr_vals[i]
            trailing_stop = running_max - trail_k * current_atr if not np.isnan(current_atr) else -np.inf

            hit_stop = close[i] <= trailing_stop
            time_exit = bars_held >= hold_max

            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                running_max = np.nan

    return entries, exits