import pandas as pd
import numpy as np

PARAM_SPACE = {
    "thr": (0.1, 2.0, "float"),
    "atr_n": (5, 50, "int"),
    "asia_window_hours": (4, 16, "int"),
    "hold_bars": (1, 12, "int"),
    "london_open_hour": (5, 11, "int"),
}


def indicators(df, thr, atr_n, asia_window_hours, hold_bars, london_open_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_last_asia = close.shift(1)
    open_first_asia = open_.shift(asia_window_hours)
    r_asia = close_last_asia / open_first_asia - 1.0

    atr_ref = atr.shift(1)
    atr_pct = atr_ref / close_last_asia

    asia_high = high.rolling(asia_window_hours, min_periods=asia_window_hours).max().shift(1)

    is_london_open = (df.index.hour == london_open_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["r_asia"] = r_asia
    out["atr_pct"] = atr_pct
    out["asia_high"] = asia_high
    out["is_london_open"] = is_london_open
    return out


def generate_signals(df, thr, atr_n, asia_window_hours, hold_bars, london_open_hour):
    ind = indicators(df, thr, atr_n, asia_window_hours, hold_bars, london_open_hour)

    r_asia = ind["r_asia"]
    atr_pct = ind["atr_pct"]
    asia_high = ind["asia_high"]
    is_london_open = ind["is_london_open"] > 0.5

    threshold = -thr * atr_pct
    weak_asia = r_asia < threshold

    entries = (is_london_open & weak_asia).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    entry_pos = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    has_active = ~entry_pos.isna().values
    bars_since_entry = idx_arr - entry_pos.values

    active_level = pd.Series(
        np.where(entries.values, asia_high.values, np.nan), index=df.index
    ).ffill()

    hold_exit = has_active & (bars_since_entry == hold_bars)
    breach_exit = (
        has_active
        & (bars_since_entry >= 0)
        & (df["high"].values > active_level.values)
    )

    exits = pd.Series(hold_exit | breach_exit, index=df.index).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits