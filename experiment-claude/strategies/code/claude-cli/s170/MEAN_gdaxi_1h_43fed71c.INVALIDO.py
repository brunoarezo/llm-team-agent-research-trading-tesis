import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 2.5, "float"),
    "atr_n": (10, 90, "int"),
    "ma_n": (50, 350, "int"),
    "hold_max": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, k_sigma, atr_n, ma_n, hold_max, stop_atr):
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

    atr_raw_pct = (tr.rolling(atr_n, min_periods=atr_n).mean() / close)
    atr_ref = atr_raw_pct.shift(1)

    day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = (day != day.shift(1)).astype(float)

    last_close_per_day = close.groupby(day).transform("last")
    day_last_close = last_close_per_day.groupby(day).first()
    prev_session_close_per_day = day_last_close.shift(1)
    close_prev_sesion = day.map(prev_session_close_per_day)

    r_ap = (close - close_prev_sesion) / close_prev_sesion

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_ref"] = atr_ref
    out["is_first_bar"] = is_first_bar
    out["close_prev_sesion"] = close_prev_sesion
    out["r_ap"] = r_ap
    out["sma"] = sma
    out["gap_threshold"] = -k_sigma * atr_ref
    return out


def generate_signals(df, k_sigma, atr_n, ma_n, hold_max, stop_atr):
    ind = indicators(df, k_sigma, atr_n, ma_n, hold_max, stop_atr)

    close = df["close"]
    low = df["low"]

    is_first_bar = ind["is_first_bar"] > 0.5
    r_ap = ind["r_ap"]
    atr_ref = ind["atr_ref"]
    sma = ind["sma"]
    close_prev_sesion = ind["close_prev_sesion"]

    valid = (
        r_ap.notna()
        & atr_ref.notna()
        & sma.notna()
        & close_prev_sesion.notna()
        & (atr_ref > 0)
    )

    entries_raw = (
        is_first_bar
        & valid
        & (r_ap <= -k_sigma * atr_ref)
        & (close > sma)
    ).to_numpy()

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    prev_close_arr = close_prev_sesion.to_numpy()
    atr_ref_arr = atr_ref.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_prev_close = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                in_position = True
                entries[i] = True
                entry_prev_close = prev_close_arr[i]
                stop_level = low_arr[i] * (1.0 - stop_atr * atr_ref_arr[i])
                bars_held = 0
        else:
            bars_held += 1
            recovered = close_arr[i] >= entry_prev_close
            hold_exceeded = bars_held >= hold_max
            stopped = low_arr[i] < stop_level

            if recovered or hold_exceeded or stopped:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits