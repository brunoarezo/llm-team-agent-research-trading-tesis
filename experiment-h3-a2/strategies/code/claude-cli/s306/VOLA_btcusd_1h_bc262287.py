import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_bars": (2, 6, "int"),
    "umbral_sigma": (1.5, 4.0, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_max": (6, 60, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, k_bars, umbral_sigma, vol_mult, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    ret_k = close.pct_change(k_bars)
    shock_score = (ret_k * close) / atr24.replace(0, np.nan)

    vol_avg48 = volume.rolling(48, min_periods=48).mean()
    vol_ratio = volume / vol_avg48.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    sma12 = close.rolling(12, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["shock_score"] = shock_score
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["sma12"] = sma12
    return out


def generate_signals(df, k_bars, umbral_sigma, vol_mult, hold_max, stop_atr):
    ind = indicators(df, k_bars, umbral_sigma, vol_mult, hold_max, stop_atr)
    close = df["close"]

    shock_ok = ind["shock_score"] < -umbral_sigma
    vol_ok = ind["vol_ratio"] > vol_mult
    pos_ok = ind["close_pos"] < (1.0 / 3.0)

    trigger = (shock_ok & vol_ok & pos_ok).fillna(False)

    entries = trigger.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma12_arr = ind["sma12"].to_numpy()
    atr_arr = ind["atr24"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_held += 1
            price = close_arr[i]
            sma = sma12_arr[i]
            atr = atr_arr[i]

            stop_hit = (not np.isnan(atr)) and (price < entry_price - stop_atr * atr)
            recovered = (not np.isnan(sma)) and (price >= sma)
            time_hit = bars_held >= hold_max

            if stop_hit or recovered or time_hit:
                exits_arr[i] = True
                in_pos = False
                entry_price = np.nan
                bars_held = 0
        else:
            if entries_arr[i]:
                in_pos = True
                entry_price = close_arr[i]
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits