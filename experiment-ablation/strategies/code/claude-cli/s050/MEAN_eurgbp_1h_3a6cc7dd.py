import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k_break": (0.1, 0.5, "float"),
    "k_stop": (0.5, 2.0, "float"),
    "vol_pct": (70.0, 95.0, "float"),
    "lookback_vol": (200, 800, "int"),
}


def _session_range(df):
    """Rango 06:00-15:00 UTC: máximo y mínimo acumulados solo dentro de esa ventana,
    congelados (ffill) para el resto del día. No usa información futura porque
    el máximo/mínimo se calcula con expanding() dentro de la propia sesión."""
    idx = df.index
    hour = idx.hour
    date = idx.date

    in_window = (hour >= 6) & (hour < 15)

    day_df = pd.DataFrame(index=idx)
    day_df["date"] = date
    day_df["high"] = df["high"]
    day_df["low"] = df["low"]
    day_df["in_window"] = in_window

    high_win = day_df["high"].where(day_df["in_window"])
    low_win = day_df["low"].where(day_df["in_window"])

    grp = day_df.groupby("date")
    range_high = high_win.groupby(day_df["date"]).cummax()
    range_low = low_win.groupby(day_df["date"]).cummin()

    range_high = range_high.groupby(day_df["date"]).ffill()
    range_low = range_low.groupby(day_df["date"]).ffill()

    return range_high, range_low, pd.Series(date, index=idx)


def indicators(df, atr_period, k_break, k_stop, vol_pct, lookback_vol):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    atr_threshold = atr.rolling(
        lookback_vol, min_periods=max(20, lookback_vol // 5)
    ).quantile(vol_pct / 100.0)

    range_high, range_low, day = _session_range(df)
    range_mid = (range_high + range_low) / 2.0

    bar_range = (high - low).replace(0, np.nan)
    bar_pos = (close - low) / bar_range

    hour = df.index.hour
    in_entry_window = (hour >= 15) & (hour < 17)

    distance_below = range_low - close
    break_threshold = k_break * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_mid"] = range_mid
    out["bar_pos"] = bar_pos
    out["distance_below"] = distance_below
    out["break_threshold"] = break_threshold
    out["in_entry_window"] = in_entry_window
    out["day"] = day

    return out


def generate_signals(df, atr_period, k_break, k_stop, vol_pct, lookback_vol):
    ind = indicators(df, atr_period, k_break, k_stop, vol_pct, lookback_vol)

    close = df["close"]
    hour = df.index.hour

    low_regime = ind["atr"] <= ind["atr_threshold"]

    raw_entry = (
        ind["in_entry_window"]
        & (ind["distance_below"] > ind["break_threshold"])
        & (ind["bar_pos"] <= 1.0 / 3.0)
        & low_regime
        & ind["range_low"].notna()
        & ind["atr"].notna()
        & ind["atr_threshold"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_day = None

    range_mid = ind["range_mid"].to_numpy()
    day_arr = ind["day"].to_numpy()
    close_arr = close.to_numpy()
    hour_arr = hour.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                entry_day = day_arr[i]
                entries.iloc[i] = True
        else:
            same_day = day_arr[i] == entry_day
            stop_level = entry_price - k_stop * atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan

            hit_target = same_day and (not np.isnan(range_mid[i])) and close_arr[i] >= range_mid[i]
            hit_time = same_day and hour_arr[i] >= 21
            hit_stop = (not np.isnan(stop_level)) and close_arr[i] <= stop_level
            end_of_day = not same_day

            if hit_target or hit_time or hit_stop or end_of_day:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_day = None

    return entries, exits