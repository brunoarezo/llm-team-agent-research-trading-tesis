import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "ret_n": (3, 20, "int"),
    "hold_bars": (3, 24, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, ma_n, ret_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ret_prev = close.pct_change(ret_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    weekday = df.index.weekday.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    is_mon_tue = weekday.isin([0, 1])
    is_asia_first_half = (hour >= 0) & (hour < 6)

    below_ma = close < ma
    neg_ret = ret_prev < 0

    raw_signal = is_mon_tue & is_asia_first_half & below_ma & neg_ret

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_prev"] = ret_prev
    out["atr14"] = atr14
    out["is_mon_tue"] = is_mon_tue.astype(float)
    out["is_asia_first_half"] = is_asia_first_half.astype(float)
    out["below_ma"] = below_ma.astype(float)
    out["neg_ret"] = neg_ret.astype(float)
    out["raw_signal"] = raw_signal.astype(float)
    return out


def generate_signals(df, ma_n, ret_n, hold_bars, stop_atr):
    ind = indicators(df, ma_n, ret_n, hold_bars, stop_atr)
    close = df["close"]

    raw_signal = ind["raw_signal"].astype(bool)
    ma = ind["ma"]
    atr14 = ind["atr14"]

    # Entrada en la apertura de la barra siguiente a la señal.
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    atr_arr = atr14.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        atr_at_entry = atr_arr[i]
        if np.isnan(atr_at_entry):
            atr_at_entry = 0.0
        stop_level = entry_price - stop_atr * atr_at_entry

        exit_j = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, n):
            price_j = close_arr[j]
            ma_j = ma_arr[j]

            hit_ma = (not np.isnan(ma_j)) and (price_j > ma_j)
            hit_stop = price_j < stop_level
            hit_time = j >= max_j

            if hit_ma or hit_stop or hit_time:
                exit_j = j
                break

        if exit_j is not None:
            exits.iloc[exit_j] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits