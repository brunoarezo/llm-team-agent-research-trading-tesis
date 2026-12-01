import pandas as pd
import numpy as np

PARAM_SPACE = {
    "casc_mult": (1.5, 4.0, "float"),
    "close_pos": (0.20, 0.50, "float"),
    "trend_len": (20, 120, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_max": (4, 24, "int"),
}


def _session_hour_mask(index):
    hours = index.hour
    return (hours >= 23) | (hours < 6)


def indicators(df, casc_mult, close_pos, trend_len, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    rng_median = rng.rolling(200, min_periods=50).median()
    rng_ratio = rng / rng_median

    close_frac = (close - low) / (high - low).replace(0, np.nan)

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    in_session = _session_hour_mask(df.index)
    mid_point = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "range": rng,
            "range_median200": rng_median,
            "range_ratio": rng_ratio,
            "close_frac": close_frac,
            "trend_ma": trend_ma,
            "atr14": atr,
            "in_session": in_session.astype(float),
            "mid_point": mid_point,
        },
        index=df.index,
    )
    return out


def generate_signals(df, casc_mult, close_pos, trend_len, stop_atr, hold_max):
    ind = indicators(df, casc_mult, close_pos, trend_len, stop_atr, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_bearish = close < df["open"]

    cascade = ind["range_ratio"] > casc_mult
    sold_off_close = ind["close_frac"] < close_pos
    non_destructive = close > ind["trend_ma"]

    valid_data = (
        ind["range_median200"].notna()
        & ind["trend_ma"].notna()
        & ind["atr14"].notna()
        & ind["close_frac"].notna()
    )

    signal_bar = (
        (ind["in_session"] > 0.5)
        & cascade
        & is_bearish
        & sold_off_close
        & non_destructive
        & valid_data
    )

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = high.where(signal_bar)
    signal_low = low.where(signal_bar)
    signal_mid = ind["mid_point"].where(signal_bar)
    signal_atr = ind["atr14"].where(signal_bar)

    in_position = False
    entry_idx = -1
    ref_mid = np.nan
    ref_low = np.nan
    ref_atr = np.nan

    close_arr = close.values
    entries_arr = entries.values
    mid_arr = signal_mid.values
    low_arr = signal_low.values
    atr_arr = signal_atr.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= ref_mid
            hit_stop = close_arr[i] < (ref_low - stop_atr * ref_atr)
            timed_out = bars_held >= hold_max
            if hit_target or hit_stop or timed_out:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            # signal bar is the previous bar (i-1) since entry fires next bar
            sig_i = i - 1
            if sig_i >= 0 and not np.isnan(mid_arr[sig_i]):
                in_position = True
                entry_idx = i
                ref_mid = mid_arr[sig_i]
                ref_low = low_arr[sig_i]
                ref_atr = atr_arr[sig_i]
            else:
                entries_arr[i] = False

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits