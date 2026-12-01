import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "mult_vol": (1.2, 4.0, "float"),
    "mult_rango": (0.3, 1.2, "float"),
    "sl_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, n_vol):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(n_vol, min_periods=n_vol).mean()


def indicators(df, n_vol, mult_vol, mult_rango, sl_atr, hold_max):
    vol_ma = df["volume"].rolling(n_vol, min_periods=n_vol).mean()
    volume_ratio = df["volume"] / vol_ma

    atr = _atr(df, n_vol)

    rango = df["high"] - df["low"]
    range_ratio = rango / atr

    denom = rango.replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / denom
    close_pos = close_pos.fillna(0.5)

    high_activity = volume_ratio > mult_vol
    low_displacement = range_ratio < mult_rango
    lower_third = close_pos < (1.0 / 3.0)

    signal_bar = (high_activity & low_displacement & lower_third).astype(int)

    out = pd.DataFrame(index=df.index)
    out["vol_ma"] = vol_ma
    out["volume_ratio"] = volume_ratio
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["signal_bar"] = signal_bar
    return out


def generate_signals(df, n_vol, mult_vol, mult_rango, sl_atr, hold_max):
    ind = indicators(df, n_vol, mult_vol, mult_rango, sl_atr, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    atr = ind["atr"].values
    sig = ind["signal_bar"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    ref_high = np.nan
    ref_low = np.nan
    ref_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            take_profit = close[i] > ref_high
            stop_level = ref_low - sl_atr * ref_atr
            stop_loss = (not np.isnan(stop_level)) and close[i] < stop_level
            timeout = bars_held >= hold_max

            if take_profit or stop_loss or timeout:
                exits_arr[i] = True
                in_position = False
        else:
            if i > 0 and sig[i - 1] == 1:
                entries_arr[i] = True
                in_position = True
                ref_high = high[i - 1]
                ref_low = low[i - 1]
                ref_atr = atr[i - 1]
                bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits