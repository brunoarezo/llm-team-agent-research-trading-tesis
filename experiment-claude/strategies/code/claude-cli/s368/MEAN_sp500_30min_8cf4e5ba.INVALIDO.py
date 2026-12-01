import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_open": (0.3, 2.0, "float"),
    "atr_window": (5, 30, "int"),
    "tick_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "close_frac": (0.3, 0.9, "float"),
}


def indicators(df, k_open, atr_window, tick_mult, hold_bars, close_frac):
    idx = df.index

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # Fecha de sesion por barra (objeto date plano, no DatetimeIndex -> evita
    # cualquier problema de freq con .shift()).
    dates = pd.Series(idx.date, index=idx)
    prev_dates = dates.shift(1)
    is_first_bar = (dates != prev_dates) | prev_dates.isna()

    # True range y ATR calculados solo con barras ya cerradas (shift(1) al final).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(atr_window, min_periods=atr_window).mean()
    atr = atr_raw.shift(1)

    bar_change = close - open_

    # Volumen de la primera barra de cada sesion; mediana de las ultimas
    # atr_window primeras barras, excluyendo la sesion actual (shift(1)).
    first_bar_volume = volume.where(is_first_bar)
    fb_vol_series = first_bar_volume.dropna()
    fb_median_on_fb = fb_vol_series.rolling(atr_window, min_periods=atr_window).median().shift(1)
    fb_median = fb_median_on_fb.reindex(idx)

    rng = high - low
    close_frac_level = low + close_frac * rng

    out = pd.DataFrame(
        {
            "is_first_bar": is_first_bar.astype(float),
            "atr": atr,
            "bar_change": bar_change,
            "fb_median_volume": fb_median,
            "volume_threshold": tick_mult * fb_median,
            "close_frac_level": close_frac_level,
            "range": rng,
        },
        index=idx,
    )
    return out


def generate_signals(df, k_open, atr_window, tick_mult, hold_bars, close_frac):
    ind = indicators(df, k_open, atr_window, tick_mult, hold_bars, close_frac)

    is_first_bar = ind["is_first_bar"] > 0.5
    cond_a = ind["bar_change"] < (-k_open * ind["atr"])
    cond_b = df["volume"] > ind["volume_threshold"]
    cond_c = df["close"] > ind["close_frac_level"]
    valid = ind["atr"].notna() & ind["volume_threshold"].notna()

    raw_entries = (is_first_bar & cond_a & cond_b & cond_c & valid).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    dates_arr = df.index.date
    raw_entries_arr = raw_entries.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            entry_high = high_arr[entry_i]
            entry_low = low_arr[entry_i]
            session_changed = dates_arr[i] != dates_arr[entry_i]
            hit_target = close_arr[i] > entry_high
            hit_stop = close_arr[i] < entry_low
            time_out = bars_held >= hold_bars

            if hit_target or hit_stop or time_out or session_changed:
                final_exits[i] = True
                in_position = False

        if (not in_position) and raw_entries_arr[i]:
            final_entries[i] = True
            in_position = True
            entry_i = i

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)

    return entries, exits