import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 80, "int"),
    "purge_mult": (1.3, 3.0, "float"),
    "exhaust_frac": (0.4, 0.95, "float"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, lookback, purge_mult, exhaust_frac, hold_max, stop_atr):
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

    avg_tr = tr.rolling(lookback, min_periods=lookback).mean().shift(1)
    avg_vol = volume.rolling(lookback, min_periods=lookback).mean().shift(1)

    bar_return = close - prev_close

    purge_bar = (
        (bar_return < 0)
        & (tr > purge_mult * avg_tr)
        & (volume > purge_mult * avg_vol)
    )

    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["avg_tr"] = avg_tr
    out["avg_vol"] = avg_vol
    out["purge_bar"] = purge_bar
    out["purge_low"] = low.where(purge_bar)
    out["purge_high"] = high.where(purge_bar)
    out["exhaust_threshold"] = exhaust_frac * avg_vol
    out["atr14"] = atr14
    return out


def generate_signals(df, lookback, purge_mult, exhaust_frac, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, lookback, purge_mult, exhaust_frac, hold_max, stop_atr)

    purge_bar = ind["purge_bar"]
    # Nivel de referencia de la barra de purga inmediatamente anterior
    prev_purge_low = ind["purge_low"].shift(1)
    prev_purge_high = ind["purge_high"].shift(1)
    prev_purge_flag = purge_bar.shift(1).fillna(False).astype(bool)
    prev_avg_vol = ind["avg_vol"].shift(1)

    no_new_low = low >= prev_purge_low
    exhaustion = df["volume"] < (exhaust_frac * prev_avg_vol)

    entries = (
        prev_purge_flag
        & no_new_low
        & exhaustion
        & prev_purge_low.notna()
        & prev_avg_vol.notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    entries_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                target_price = prev_purge_high.to_numpy()[i]
                entries_final[i] = True
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr_arr[entry_idx] if not np.isnan(atr_arr[entry_idx]) else -np.inf
            hit_target = (not np.isnan(target_price)) and (close_arr[i] > target_price)
            hit_time = bars_held >= hold_max
            hit_stop = close_arr[i] < stop_level

            if hit_target or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_price = np.nan

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits