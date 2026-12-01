import pandas as pd
import numpy as np

PARAM_SPACE = {
    "wick_k": (0.3, 1.2, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "vol_len": (10, 40, "int"),
    "ctx_len": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, wick_k, vol_mult, vol_len, ctx_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low
    lower_wick = np.minimum(open_, close) - low
    # evitar división por cero cuando high == low
    wick_ratio = lower_wick / rng.replace(0, np.nan)

    close_pos = (close - low) / rng.replace(0, np.nan)

    vol_sma = volume.rolling(vol_len, min_periods=vol_len).mean()
    vol_ratio = volume / vol_sma.replace(0, np.nan)

    ctx_sma = close.rolling(ctx_len, min_periods=ctx_len).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["lower_wick"] = lower_wick
    out["wick_ratio"] = wick_ratio
    out["close_pos"] = close_pos
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = vol_ratio
    out["ctx_sma"] = ctx_sma
    return out


def generate_signals(df, wick_k, vol_mult, vol_len, ctx_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, wick_k, vol_mult, vol_len, ctx_len, hold_max)

    rng_ok = (high > low)
    long_wick = rng_ok & (ind["wick_ratio"] > wick_k)
    recovered_close = rng_ok & (close > (low + 0.6 * ind["range"]))
    extreme_vol = ind["vol_ratio"] > vol_mult
    below_ctx = close < ind["ctx_sma"]

    signal_bar = (long_wick & recovered_close & extreme_vol & below_ctx).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_high = np.nan
    signal_low = np.nan
    bars_in_trade = 0
    in_position = False

    sig_arr = signal_bar.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False
            if close_arr[i] > signal_high:
                exit_now = True
            elif close_arr[i] < signal_low:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                signal_high = np.nan
                signal_low = np.nan
                bars_in_trade = 0
            continue

        if sig_arr[i]:
            entries_arr[i] = True
            in_position = True
            signal_high = high_arr[i]
            signal_low = low_arr[i]
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits