import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (4, 20, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "pos_min": (0.4, 0.9, "float"),
    "n_trend": (20, 200, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_caida, k_sigma, pos_min, n_trend, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_caida, min_periods=n_caida).mean()

    cum_ret = close - close.shift(n_caida)
    z_caida = cum_ret / atr.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    atr_n = n_caida
    atr_full = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["z_caida"] = z_caida
    out["close_pos"] = close_pos
    out["sma_trend"] = sma_trend
    out["above_trend"] = (close > sma_trend).astype(float)
    out["atr_full"] = atr_full
    return out


def generate_signals(df, n_caida, k_sigma, pos_min, n_trend, hold_bars):
    ind = indicators(df, n_caida, k_sigma, pos_min, n_trend, hold_bars)

    z_caida = ind["z_caida"]
    close_pos = ind["close_pos"]
    above_trend = ind["above_trend"] > 0

    caida_extrema = z_caida < -k_sigma
    agotamiento = close_pos > pos_min
    regimen_ok = above_trend

    entries_raw = caida_extrema & agotamiento & regimen_ok
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr = ind["atr_full"].to_numpy()
    entries_arr = entries_raw.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    stop_atr = 2.0

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cur_atr = atr[i]
            hit_stop = False
            if not np.isnan(cur_atr) and not np.isnan(entry_price):
                if close[i] < entry_price - stop_atr * cur_atr:
                    hit_stop = True
            if bars_in_trade >= hold_bars or hit_stop:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
                entry_price = close[i]

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits