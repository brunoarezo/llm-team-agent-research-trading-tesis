import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 6, "int"),
    "n": (10, 60, "int"),
    "f_vol": (0.3, 0.9, "float"),
    "hold_max": (5, 60, "int"),
    "m_stop": (1.0, 4.0, "float"),
}


def indicators(df, k, n, f_vol, hold_max, m_stop):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    sma_close = close.rolling(n, min_periods=n).mean()

    diff = close.diff()
    descending_step = (diff < 0).astype(int)
    descending_run = descending_step.rolling(k, min_periods=k).sum()
    is_descending_seq = descending_run == k

    vol_k_mean = volume.rolling(k, min_periods=k).mean()

    vol_hist_median = volume.shift(k).rolling(100, min_periods=100).median()

    vol_contraction_ratio = vol_k_mean / (vol_hist_median * f_vol)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_close"] = sma_close
    out["is_descending_seq"] = is_descending_seq
    out["vol_k_mean"] = vol_k_mean
    out["vol_hist_median"] = vol_hist_median
    out["vol_contraction_ratio"] = vol_contraction_ratio
    out["atr24"] = atr
    return out


def generate_signals(df, k, n, f_vol, hold_max, m_stop):
    close = df["close"]
    ind = indicators(df, k, n, f_vol, hold_max, m_stop)

    sma_close = ind["sma_close"]
    is_descending_seq = ind["is_descending_seq"]
    vol_contraction_ratio = ind["vol_contraction_ratio"]
    atr = ind["atr24"]

    cond_a = is_descending_seq
    cond_b = close < sma_close
    cond_c = vol_contraction_ratio < 1.0

    setup = (cond_a & cond_b & cond_c).fillna(False)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    sma_vals = sma_close.values
    atr_vals = atr.values
    setup_vals = setup.values

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            price = close_vals[i]
            sma = sma_vals[i]
            a = atr_vals[i]

            reverted = (not np.isnan(sma)) and price > sma
            stop_hit = (not np.isnan(a)) and price < entry_price - m_stop * a
            time_hit = bars_in_trade >= hold_max

            if reverted or stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if i > 0 and setup_vals[i - 1]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits