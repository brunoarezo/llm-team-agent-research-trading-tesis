import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.5, 4.0, "float"),
    "impulse_bars": (1, 6, "int"),
    "ma_trend": (20, 150, "int"),
    "hold_max": (6, 72, "int"),
    "stop_atr": (1.0, 6.0, "float"),
}

_ATR_WINDOW = 24  # fijo: ~1 dia de barras 1h, no es parametro libre


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k_atr, impulse_bars, ma_trend, hold_max, stop_atr):
    close = df["close"]
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    in_window_np = ((dow == 4) & (hour >= 21)) | (dow == 5) | (dow == 6)
    in_window = pd.Series(in_window_np, index=idx)

    prev_in_window = in_window.shift(1).fillna(False).astype(bool)
    start_of_window = in_window & (~prev_in_window)

    monday_open_bar_np = (dow == 0) & (~in_window_np)
    monday_open_bar = pd.Series(monday_open_bar_np, index=idx) & prev_in_window

    atr_raw = _true_range(df).rolling(_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()

    ref_close_at_start = close.shift(1).where(start_of_window)
    ref_close = ref_close_at_start.ffill().where(in_window)

    atr_at_start = atr_raw.shift(1).where(start_of_window)
    atr_ref = atr_at_start.ffill().where(in_window)

    weekend_group_id = start_of_window.cumsum().where(in_window)

    ret_since_ref = close / ref_close - 1.0
    impulse_ret = close.pct_change(impulse_bars)
    sma_trend = close.rolling(ma_trend, min_periods=ma_trend).mean()

    out = pd.DataFrame(index=idx)
    out["in_window"] = in_window.astype(float)
    out["start_of_window"] = start_of_window.astype(float)
    out["monday_open_bar"] = monday_open_bar.astype(float)
    out["weekend_group_id"] = weekend_group_id
    out["ref_close"] = ref_close
    out["atr_ref"] = atr_ref
    out["ret_since_ref"] = ret_since_ref
    out["impulse_ret"] = impulse_ret
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, k_atr, impulse_bars, ma_trend, hold_max, stop_atr):
    ind = indicators(df, k_atr, impulse_bars, ma_trend, hold_max, stop_atr)
    close = df["close"]

    in_window = ind["in_window"] > 0.5
    monday_open_bar = ind["monday_open_bar"] > 0.5
    ref_close = ind["ref_close"]
    atr_ref = ind["atr_ref"]
    ret_since_ref = ind["ret_since_ref"]
    impulse_ret = ind["impulse_ret"]
    sma_trend = ind["sma_trend"]
    weekend_group_id = ind["weekend_group_id"]

    atr_ref_pct = atr_ref / ref_close

    cond1 = ret_since_ref < (-k_atr * atr_ref_pct)
    cond2 = impulse_ret < 0.0
    cond3 = close > sma_trend

    raw_signal = (in_window & cond1 & cond2 & cond3).fillna(False)

    group_key = weekend_group_id.where(weekend_group_id.notna(), -1.0)
    signal_cumsum = raw_signal.astype(int).groupby(group_key).cumsum()
    entries = raw_signal & (signal_cumsum == 1)

    n = len(df)
    close_arr = close.to_numpy()
    ref_close_arr = ref_close.to_numpy()
    atr_ref_arr = atr_ref.to_numpy()
    monday_arr = monday_open_bar.to_numpy()
    entries_arr = entries.to_numpy()

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries_arr)

    for pos in entry_positions:
        entry_price = close_arr[pos]
        ref_at_entry = ref_close_arr[pos]
        atr_at_entry = atr_ref_arr[pos]
        max_scan = min(n - 1, pos + int(hold_max))

        exit_pos = max_scan
        for j in range(pos + 1, max_scan + 1):
            price_j = close_arr[j]
            if monday_arr[j]:
                exit_pos = j
                break
            if not np.isnan(ref_at_entry) and price_j >= ref_at_entry:
                exit_pos = j
                break
            if not np.isnan(atr_at_entry) and (entry_price - price_j) > stop_atr * atr_at_entry:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits