import numpy as np
import pandas as pd

# Ventana horaria fija de solapamiento Europa / apertura EE.UU. (UTC, barras cerradas)
WINDOW_START_HOUR = 14
WINDOW_END_HOUR = 17

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.05, 0.6, "float"),
    "hold_bars": (1, 6, "int"),
    "upper_frac": (0.5, 0.9, "float"),
}


def _daily_atr_fraction(df, atr_n):
    """ATR diario medio (en fracción de precio), disponible de forma causal
    al inicio de cada día de trading (usa solo días completos anteriores)."""
    day_key = df.index.normalize()

    daily_open = df.groupby(day_key)["open"].first()
    daily_high = df.groupby(day_key)["high"].max()
    daily_low = df.groupby(day_key)["low"].min()
    daily_close = df.groupby(day_key)["close"].last()

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Solo puede usarse el ATR calculado con días ya cerrados: se desplaza
    # un día para que el valor disponible en el día D provenga de D-1.
    atr_daily_avail = atr_daily.shift(1)

    atr_points_per_bar = atr_daily_avail.reindex(day_key).to_numpy()
    open_per_bar = daily_open.reindex(day_key).to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        atr_frac = atr_points_per_bar / open_per_bar

    return pd.Series(atr_frac, index=df.index), day_key


def indicators(df, atr_n, k_atr, hold_bars, upper_frac):
    day_key = df.index.normalize()
    hour = df.index.hour

    day_open = df.groupby(day_key)["open"].transform("first")
    cum_ret = (df["close"] - day_open) / day_open
    cum_ret_prev = cum_ret.groupby(day_key).shift(1)

    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev_close = df["close"].shift(1)
    prev_same_day = day_key == pd.Series(day_key, index=df.index).shift(1)

    rng = (prev_high - prev_low)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_in_range_prev = (prev_close - prev_low) / rng
    pos_in_range_prev = pos_in_range_prev.where(prev_same_day)

    atr_frac, _ = _daily_atr_fraction(df, atr_n)
    threshold = k_atr * atr_frac

    in_window = pd.Series(
        (hour >= WINDOW_START_HOUR) & (hour <= WINDOW_END_HOUR), index=df.index
    )

    out = pd.DataFrame(
        {
            "hour": hour,
            "in_window": in_window.astype(float),
            "cum_ret_prev": cum_ret_prev,
            "atr_frac": atr_frac,
            "threshold": threshold,
            "pos_in_range_prev": pos_in_range_prev,
            "upper_frac_level": pd.Series(upper_frac, index=df.index),
        }
    )
    return out


def generate_signals(df, atr_n, k_atr, hold_bars, upper_frac):
    ind = indicators(df, atr_n, k_atr, hold_bars, upper_frac)

    hour = ind["hour"].to_numpy()
    in_window = ind["in_window"].to_numpy().astype(bool)

    cum_ret_prev = ind["cum_ret_prev"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    pos_in_range_prev = ind["pos_in_range_prev"].to_numpy()

    valid = (
        ~np.isnan(cum_ret_prev)
        & ~np.isnan(threshold)
        & ~np.isnan(pos_in_range_prev)
    )

    raw_entry = np.zeros(len(df), dtype=bool)
    raw_entry[valid] = (
        (cum_ret_prev[valid] > 0.0)
        & (cum_ret_prev[valid] > threshold[valid])
        & (pos_in_range_prev[valid] > upper_frac)
    )
    raw_entry = raw_entry & in_window

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            last_window_bar = hour[i] == WINDOW_END_HOUR
            if bars_held >= hold_bars or last_window_bar or not in_window[i]:
                exits[i] = True
                in_position = False

        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits