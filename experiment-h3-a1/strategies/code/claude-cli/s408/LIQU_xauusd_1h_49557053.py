import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_rango": (1.2, 4.0, "float"),
    "n_atr": (10, 100, "int"),
    "n_min": (5, 60, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, k_rango, n_atr, n_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras hasta t-1 (sin la barra actual)
    atr_raw = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr = atr_raw.shift(1)

    range_ = high - low
    low_min = low.rolling(n_min, min_periods=n_min).min()

    range_safe = range_.where(range_ > 0, np.nan)
    close_pos = (close - low) / range_safe

    rango_cond = range_ > (k_rango * atr)
    extreme_low_cond = low <= (low_min + 1e-12)
    close_high_cond = close_pos >= 0.6

    entry_signal = (rango_cond & extreme_low_cond & close_high_cond).fillna(False)

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_": range_,
            "low_min": low_min,
            "close_pos": close_pos,
            "entry_signal": entry_signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_rango, n_atr, n_min, hold_max):
    ind = indicators(df, k_rango, n_atr, n_min, hold_max)

    entries_bool = ind["entry_signal"].fillna(False).astype(bool)
    entries_arr = np.array(entries_bool.to_numpy(), copy=True, dtype=bool)

    high_arr = np.array(df["high"].to_numpy(), copy=True, dtype=float)
    low_arr = np.array(df["low"].to_numpy(), copy=True, dtype=float)
    close_arr = np.array(df["close"].to_numpy(), copy=True, dtype=float)
    range_arr = np.array(ind["range_"].to_numpy(), copy=True, dtype=float)

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    final_entries_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            price_target_hit = close_arr[i] > entry_high
            time_stop_hit = bars_held >= hold_max
            hard_stop_hit = close_arr[i] < stop_level

            if price_target_hit or time_stop_hit or hard_stop_hit:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                stop_level = np.nan
                bars_held = 0

        if (not in_position) and entries_arr[i] and not np.isnan(range_arr[i]):
            final_entries_arr[i] = True
            in_position = True
            entry_high = high_arr[i]
            stop_level = low_arr[i] - 0.25 * range_arr[i]
            bars_held = 0

    entries = pd.Series(final_entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits