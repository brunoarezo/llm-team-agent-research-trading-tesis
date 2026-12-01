import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (1.0, 4.0, "float"),
    "f_vol": (1.2, 4.0, "float"),
    "m_stop": (1.0, 5.0, "float"),
    "hold_max": (4, 96, "int"),
    "vol_window": (48, 192, "int"),
}


def indicators(df, k_sigma, f_vol, m_stop, hold_max, vol_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_close = np.log(close)
    ret = log_close - log_close.shift(1)

    ret_std = ret.rolling(vol_window, min_periods=vol_window).std()
    vol_mean = volume.rolling(vol_window, min_periods=vol_window).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(vol_window, min_periods=vol_window).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_mean"] = vol_mean
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["threshold_ret"] = -k_sigma * ret_std
    out["threshold_vol"] = f_vol * vol_mean
    return out


def generate_signals(df, k_sigma, f_vol, m_stop, hold_max, vol_window):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, k_sigma, f_vol, m_stop, hold_max, vol_window)

    cond_ret = ind["ret"] < ind["threshold_ret"]
    cond_vol = volume > ind["threshold_vol"]
    cond_close = ind["close_pos"] < 0.33

    setup = (cond_ret & cond_vol & cond_close).fillna(False)

    # Entrada en la apertura de la barra siguiente al setup
    entry_signal = setup.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    prev_close_level = close.shift(2)  # close_{i-1} relativo a la barra de setup i, visto desde i+1
    atr_vals = ind["atr"]

    in_position = False
    entry_price = np.nan
    stop_level = np.nan
    target_level = np.nan
    bars_in_trade = 0

    close_vals = close.values
    entry_signal_vals = entry_signal.values
    target_vals = prev_close_level.values
    atr_arr = atr_vals.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            hit_target = (not np.isnan(target_level)) and (c > target_level)
            hit_stop = (not np.isnan(stop_level)) and (c < stop_level)
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                target_level = np.nan
                bars_in_trade = 0
            continue

        if entry_signal_vals[i]:
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            a = atr_arr[i]
            if np.isnan(a):
                a = 0.0
            stop_level = entry_price - m_stop * a
            target_level = target_vals[i]
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits