import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 28, "int"),
    "n_max": (10, 40, "int"),
    "k_retroceso": (0.8, 3.5, "float"),
    "frac_tics": (1.2, 3.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_atr, n_max, k_retroceso, frac_tics, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    rolling_max_close = close.rolling(window=n_max, min_periods=n_max).max()
    drawdown = rolling_max_close - close
    drawdown_thresh = k_retroceso * atr

    median_vol = volume.rolling(window=n_max, min_periods=n_max).median()
    vol_thresh = frac_tics * median_vol

    bar_range = high - low
    close_position = (close - low) / bar_range.replace(0, np.nan)

    ma_n_max = close.rolling(window=n_max, min_periods=n_max).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["drawdown"] = drawdown
    out["drawdown_thresh"] = drawdown_thresh
    out["median_vol"] = median_vol
    out["vol_thresh"] = vol_thresh
    out["close_position"] = close_position
    out["ma_n_max"] = ma_n_max
    return out


def generate_signals(df, n_atr, n_max, k_retroceso, frac_tics, hold_max):
    ind = indicators(df, n_atr, n_max, k_retroceso, frac_tics, hold_max)
    close = df["close"]

    retroceso_ok = ind["drawdown"] >= ind["drawdown_thresh"]
    volumen_ok = df["volume"] > ind["vol_thresh"]
    absorcion_ok = ind["close_position"] > 0.5

    valid = ind["atr"].notna() & ind["rolling_max_close"].notna() & ind["median_vol"].notna() & ind["close_position"].notna()

    entry_signal = retroceso_ok & volumen_ok & absorcion_ok & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    entry_signal_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ind["ma_n_max"].to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = not np.isnan(ma_arr[i]) and close_arr[i] >= ma_arr[i]
            if recovered or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
        else:
            if entry_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    return entries, exits