import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vwap_len": (40, 600, "int"),
    "buffer_bps": (0, 120, "float"),
    "slope_lag": (8, 120, "int"),
    "confirm_bars": (1, 6, "int"),
    "atr_stop_mult": (1.5, 8.0, "float"),
}


def indicators(df, vwap_len, buffer_bps, slope_lag, confirm_bars, atr_stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vwap_len = int(vwap_len)
    slope_lag = int(slope_lag)
    confirm_bars = int(confirm_bars)

    pv = (close * volume).rolling(vwap_len, min_periods=vwap_len).sum()
    vsum = volume.rolling(vwap_len, min_periods=vwap_len).sum()
    vwap = pv / vsum

    vwap_slope = vwap - vwap.shift(slope_lag)

    buffer_mult = 1.0 + (buffer_bps / 10000.0)
    above_buffer = close > (vwap * buffer_mult)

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

    above_vwap_raw = close > vwap
    persist_count = above_vwap_raw.rolling(confirm_bars, min_periods=confirm_bars).sum()
    persist_ok = persist_count >= confirm_bars

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["vwap_slope"] = vwap_slope
    out["above_buffer"] = above_buffer
    out["persist_ok"] = persist_ok
    out["atr"] = atr
    out["close_above_vwap"] = above_vwap_raw
    return out


def generate_signals(df, vwap_len, buffer_bps, slope_lag, confirm_bars, atr_stop_mult):
    ind = indicators(df, vwap_len, buffer_bps, slope_lag, confirm_bars, atr_stop_mult)
    close = df["close"]

    vwap = ind["vwap"]
    vwap_rising = ind["vwap_slope"] > 0
    above_buffer = ind["above_buffer"]
    persist_ok = ind["persist_ok"]
    atr = ind["atr"]

    long_condition = (above_buffer & vwap_rising & persist_ok).fillna(False)

    valid = vwap.notna() & atr.notna()
    entries_raw = (long_condition & valid).to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy(copy=True)
    vwap_vals = vwap.to_numpy(copy=True)
    atr_vals = atr.to_numpy(copy=True)

    in_position = False
    peak_close = -np.inf

    for i in range(n):
        if in_position:
            if close_vals[i] > peak_close:
                peak_close = close_vals[i]

            lost_level = close_vals[i] < vwap_vals[i] if not np.isnan(vwap_vals[i]) else False
            trail_stop = (
                (peak_close - close_vals[i]) >= atr_stop_mult * atr_vals[i]
                if not np.isnan(atr_vals[i])
                else False
            )

            if lost_level or trail_stop:
                exits[i] = True
                in_position = False
                peak_close = -np.inf
                continue

        if not in_position:
            if i > 0 and entries_raw[i - 1]:
                entries[i] = True
                in_position = True
                peak_close = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits