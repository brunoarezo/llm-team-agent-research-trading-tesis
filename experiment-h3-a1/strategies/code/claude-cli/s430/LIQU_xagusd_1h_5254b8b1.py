import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (100, 1500, "int"),
    "drop_pct": (0.01, 0.15, "float"),
    "tick_pct": (0.6, 0.97, "float"),
    "revert_frac": (0.2, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def _london_ny_overlap(index):
    # Solapamiento Londres-Nueva York, aprox. 12:00-16:00 UTC
    hours = index.hour
    return (hours >= 12) & (hours < 16)


def indicators(df, lookback, drop_pct, tick_pct, revert_frac, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Percentil rodante del retorno (caída extrema) y del volumen (proxy de tics)
    ret_rank = ret.rolling(lookback, min_periods=lookback).rank(pct=True)
    vol_rank = volume.rolling(lookback, min_periods=lookback).rank(pct=True)

    is_overlap = pd.Series(_london_ny_overlap(df.index), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_rank"] = ret_rank
    out["vol_rank"] = vol_rank
    out["is_overlap"] = is_overlap.astype(float)
    out["bar_range"] = (high - low)
    out["bar_low"] = low
    return out


def generate_signals(df, lookback, drop_pct, tick_pct, revert_frac, hold_bars):
    ind = indicators(df, lookback, drop_pct, tick_pct, revert_frac, hold_bars)

    cap_bar = (
        (ind["ret_rank"] <= drop_pct)
        & (ind["vol_rank"] >= tick_pct)
        & (ind["is_overlap"] > 0.5)
    )

    # La entrada ocurre en la barra SIGUIENTE a la barra de capitulación cerrada
    entries = cap_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    cap_low = ind["bar_low"].to_numpy()
    cap_range = ind["bar_range"].to_numpy()
    entries_arr = entries.to_numpy()

    in_pos = False
    entry_idx = -1
    target_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            price_now = close[i]
            hit_target = (not np.isnan(target_price)) and (price_now >= target_price)
            hit_time = bars_held >= hold_bars
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_pos = False
                target_price = np.nan
                bars_held = 0

        if (not in_pos) and entries_arr[i]:
            # La barra de capitulación es la anterior (i-1); referenciamos su rango/mínimo
            cap_idx = i - 1
            if cap_idx >= 0 and not np.isnan(cap_range[cap_idx]):
                in_pos = True
                bars_held = 0
                target_price = cap_low[cap_idx] + revert_frac * cap_range[cap_idx]
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    return entries, exits