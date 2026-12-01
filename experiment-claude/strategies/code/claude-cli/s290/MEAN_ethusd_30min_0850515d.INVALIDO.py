import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "pico_tics": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, vol_n, k_caida, pico_tics, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_mean = volume.rolling(vol_n, min_periods=vol_n).mean()

    prev_high = high.shift(1)
    prev_ret = ret.shift(1)
    prev_vol = volume.shift(1)
    prev_vol_mean = vol_mean.shift(1)
    prev_ret_std = ret_std.shift(1)
    prev_low = low.shift(1)

    caida_fuerte = prev_ret < (-k_caida * prev_ret_std)
    pico_tics_flag = prev_vol > (pico_tics * prev_vol_mean)

    agotamiento = volume < vol_mean
    vela_alcista = close > open_

    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vol_n, min_periods=vol_n).mean()

    stop_price = prev_low - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_mean"] = vol_mean
    out["prev_ret"] = prev_ret
    out["prev_vol"] = prev_vol
    out["caida_fuerte"] = caida_fuerte
    out["pico_tics"] = pico_tics_flag
    out["agotamiento"] = agotamiento
    out["vela_alcista"] = vela_alcista
    out["prev_high"] = prev_high
    out["prev_low"] = prev_low
    out["atr"] = atr
    out["stop_price"] = stop_price

    return out


def generate_signals(df, vol_n, k_caida, pico_tics, hold_bars, stop_atr):
    ind = indicators(df, vol_n, k_caida, pico_tics, hold_bars, stop_atr)

    entries = (
        ind["caida_fuerte"]
        & ind["pico_tics"]
        & ind["agotamiento"]
        & ind["vela_alcista"]
    ).fillna(False)

    entries = entries.copy()
    entries.iloc[:vol_n] = False

    n = len(df)
    high = df["high"]
    close = df["close"]
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    prev_high_arr = ind["prev_high"].to_numpy()
    stop_price_arr = ind["stop_price"].to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for idx in entry_idx:
        target_high = prev_high_arr[idx]
        stop_lvl = stop_price_arr[idx]
        exit_i = min(idx + hold_bars, n - 1)

        found = False
        j = idx + 1
        upper = min(idx + hold_bars, n - 1)
        while j <= upper:
            recovered = (not np.isnan(target_high)) and (high_arr[j] >= target_high)
            stopped = (not np.isnan(stop_lvl)) and (close_arr[j] <= stop_lvl)
            if recovered or stopped:
                exits_arr[j] = True
                found = True
                break
            j += 1

        if not found:
            exits_arr[exit_i] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits