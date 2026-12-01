import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (17, 20, "int"),
    "push_k": (1.0, 3.0, "float"),
    "hold_bars": (4, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "sma_period": (100, 300, "int"),
}


def indicators(df, hora_ini, push_k, hold_bars, stop_atr, sma_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()
    atr_prev = atr14.shift(1)

    bar_range = high - low
    range_over_atr = bar_range / atr_prev.replace(0, np.nan)

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    vol_median_hour = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask = (hour == h).values
        if mask.any():
            sub = volume[mask]
            med = sub.rolling(window=120, min_periods=20).median().shift(1)
            vol_median_hour.loc[mask] = med.values

    sma_long = close.rolling(window=sma_period, min_periods=sma_period).mean()

    in_window = ((hour == hora_ini) | (hour == hora_ini + 1)).astype(int)
    bearish = (close < open_).astype(int)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["range_over_atr"] = range_over_atr
    out["close_pos"] = close_pos
    out["volume"] = volume
    out["vol_median_hour"] = vol_median_hour
    out["sma_long"] = sma_long
    out["in_window"] = in_window
    out["bearish"] = bearish
    return out


def generate_signals(df, hora_ini, push_k, hold_bars, stop_atr, sma_period):
    ind = indicators(df, hora_ini, push_k, hold_bars, stop_atr, sma_period)

    cond_liquidacion = (
        (ind["bearish"] == 1)
        & (ind["range_over_atr"] > push_k)
        & (ind["volume"] > ind["vol_median_hour"])
    )
    cond_cierre_deprimido = ind["close_pos"] <= (1.0 / 3.0)
    cond_contexto = df["close"] > ind["sma_long"]
    cond_ventana = ind["in_window"] == 1

    signal_raw = cond_liquidacion & cond_cierre_deprimido & cond_contexto & cond_ventana
    signal = signal_raw.fillna(False).to_numpy()

    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)
    atr_prev_arr = ind["atr_prev"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_open = 0.0
    entry_price = 0.0
    entry_atr = 0.0
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if signal[i] and not np.isnan(atr_prev_arr[i]):
                entries[i] = True
                in_position = True
                entry_bar_open = open_[i]
                entry_price = close[i]
                entry_atr = atr_prev_arr[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            recovered = close[i] >= entry_bar_open
            timed_out = bars_since_entry >= hold_bars
            stopped = (not np.isnan(entry_atr)) and (
                close[i] <= entry_price - stop_atr * entry_atr
            )
            if recovered or timed_out or stopped:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s