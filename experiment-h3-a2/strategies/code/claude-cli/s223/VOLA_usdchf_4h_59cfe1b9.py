import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "pct_low": (15, 35, "int"),
    "pct_high": (50, 75, "int"),
    "range_mult": (0.5, 1.5, "float"),
    "band_mult": (0.5, 3.0, "float"),
}


def indicators(df, vol_n, pct_low, pct_high, range_mult, band_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_rank_low = realized_vol.rolling(250, min_periods=vol_n).apply(
        lambda x: (x[-1] > x[:-1]).mean() * 100 if len(x) > 1 else np.nan, raw=True
    )
    vol_rank_high = vol_rank_low

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr_n = 14
    atr = tr.rolling(atr_n).mean()

    bar_range = high - low

    sma50 = close.rolling(50).mean()
    std50 = close.rolling(50).std()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_rank_low
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_vs_atr"] = bar_range / atr
    out["sma50"] = sma50
    out["std50"] = std50
    out["dist_from_sma_in_std"] = (close - sma50) / std50
    return out


def generate_signals(df, vol_n, pct_low, pct_high, range_mult, band_mult):
    ind = indicators(df, vol_n, pct_low, pct_high, range_mult, band_mult)
    close = df["close"]

    vol_percentile = ind["vol_percentile"]
    range_vs_atr = ind["range_vs_atr"]
    dist_std = ind["dist_from_sma_in_std"]
    atr = ind["atr"]

    contraction = vol_percentile < pct_low
    tight_range = range_vs_atr < range_mult
    neutral_trend = dist_std.abs() < band_mult

    entry_condition = contraction & tight_range & neutral_trend
    entries = entry_condition.shift(1).fillna(False).astype(bool)

    vol_expanded = vol_percentile > pct_high

    entries_idx = entries[entries].index
    exits = pd.Series(False, index=df.index)

    hold_max = 30
    pos = list(df.index)
    idx_map = {ts: i for i, ts in enumerate(pos)}

    in_position = False
    entry_price = None
    entry_pos = None

    for i, ts in enumerate(df.index):
        if in_position:
            bars_held = i - entry_pos
            atr_val = atr.iloc[i]
            stop_hit = (
                not np.isnan(atr_val)
                and not np.isnan(entry_price)
                and close.iloc[i] < entry_price - band_mult * atr_val
            )
            vol_end = bool(vol_expanded.iloc[i]) if not np.isnan(vol_expanded.iloc[i]) else False
            if vol_end or bars_held >= hold_max or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_pos = None

        if not in_position and bool(entries.iloc[i]):
            in_position = True
            entry_price = close.iloc[i]
            entry_pos = i

    return entries, exits