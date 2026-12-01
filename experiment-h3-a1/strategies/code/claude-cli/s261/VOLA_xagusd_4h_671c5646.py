import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "comp_pct": (5.0, 40.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "atr_mult": (0.5, 3.0, "float"),
}


def _rolling_percentile_rank(window):
    valid = window[~np.isnan(window)]
    if valid.size == 0:
        return np.nan
    last = window[-1]
    if np.isnan(last):
        return np.nan
    return 100.0 * np.mean(valid <= last)


def indicators(df, don_n, comp_pct, vol_mult, hold_max, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    channel_high_prior = high.shift(1).rolling(don_n, min_periods=don_n).max()
    channel_low_curr = low.rolling(don_n, min_periods=don_n).min()
    channel_high_curr = high.rolling(don_n, min_periods=don_n).max()
    channel_range = channel_high_curr - channel_low_curr

    range_percentile = channel_range.rolling(250, min_periods=don_n).apply(
        _rolling_percentile_rank, raw=True
    )

    vol_sma_prior = volume.shift(1).rolling(20, min_periods=20).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    exit_n = max(1, int(don_n // 2))
    exit_low_prior = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["channel_high_prior"] = channel_high_prior
    out["channel_range"] = channel_range
    out["range_percentile"] = range_percentile
    out["vol_sma_prior"] = vol_sma_prior
    out["atr14"] = atr14
    out["exit_low_prior"] = exit_low_prior
    return out


def generate_signals(df, don_n, comp_pct, vol_mult, hold_max, atr_mult):
    ind = indicators(df, don_n, comp_pct, vol_mult, hold_max, atr_mult)

    close = df["close"]
    volume = df["volume"]

    breakout_raw = close > ind["channel_high_prior"]
    compression_raw = ind["range_percentile"] < comp_pct
    volume_raw = volume > (vol_mult * ind["vol_sma_prior"])

    signal_b = (breakout_raw & compression_raw & volume_raw).fillna(False)
    entries_raw = signal_b.shift(1).fillna(False)

    close_arr = close.to_numpy(copy=True)
    entries_raw_arr = entries_raw.to_numpy(copy=True)
    exit_low_arr = ind["exit_low_prior"].to_numpy(copy=True)
    atr_arr = ind["atr14"].to_numpy(copy=True)

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1

    for i in range(n):
        px = close_arr[i]
        if np.isnan(px):
            continue

        if not in_position:
            if bool(entries_raw_arr[i]):
                entries_list[i] = True
                in_position = True
                entry_price = px
                a = atr_arr[i]
                entry_atr = a if not np.isnan(a) else 0.0
                entry_idx = i
        else:
            exit_now = False

            elow = exit_low_arr[i]
            if not np.isnan(elow) and px < elow:
                exit_now = True

            if (i - entry_idx) >= hold_max:
                exit_now = True

            if entry_atr > 0:
                price_change = px - entry_price
                if price_change < (-atr_mult * entry_atr):
                    exit_now = True

            if exit_now:
                exits_list[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_idx = -1

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)
    return entries, exits