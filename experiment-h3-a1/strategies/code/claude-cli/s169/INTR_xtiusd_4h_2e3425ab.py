import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_weeks": (5, 30, "int"),
    "atr_mult": (0.1, 1.5, "float"),
    "atr_period": (5, 40, "int"),
    "hold_bars": (2, 15, "int"),
    "stop_mult": (0.3, 3.0, "float"),
}


def _weekly_context(df, k_weeks, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Semana de trading: sabado-viernes -> el primer bar con datos de cada
    # bloque es la reapertura del domingo por la noche.
    week_period = df.index.to_period("W-FRI")

    week_high = high.groupby(week_period).max()
    week_low = low.groupby(week_period).min()
    week_range = week_high - week_low
    week_median = week_range.rolling(k_weeks, min_periods=k_weeks).median()

    # Se desplaza una semana: el valor asociado a la semana en curso es el
    # de la semana YA CERRADA anterior, nunca la propia.
    prev_week_range_by_week = week_range.shift(1)
    prev_week_median_by_week = week_median.shift(1)

    prev_week_range = week_period.map(prev_week_range_by_week)
    median_k_range = week_period.map(prev_week_median_by_week)

    prev_close = close.shift(1)
    gap = open_ - prev_close

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    wp_series = pd.Series(week_period, index=df.index)
    is_new_week = wp_series.ne(wp_series.shift(1))
    is_new_week.iloc[0] = False

    return prev_week_range, median_k_range, gap, atr, is_new_week


def indicators(df, k_weeks, atr_mult, atr_period, hold_bars, stop_mult):
    prev_week_range, median_k_range, gap, atr, is_new_week = _weekly_context(
        df, k_weeks, atr_period
    )

    out = pd.DataFrame(index=df.index)
    out["prev_week_range"] = prev_week_range
    out["median_k_range"] = median_k_range
    out["gap"] = gap
    out["atr"] = atr
    out["gap_atr_threshold"] = atr_mult * atr
    out["is_new_week"] = is_new_week.astype(float)
    out["stop_level"] = df["low"] - stop_mult * atr
    return out


def generate_signals(df, k_weeks, atr_mult, atr_period, hold_bars, stop_mult):
    ind = indicators(df, k_weeks, atr_mult, atr_period, hold_bars, stop_mult)

    is_new_week = ind["is_new_week"] > 0.5
    condition_a = ind["prev_week_range"] < ind["median_k_range"]
    condition_b = ind["gap"] < ind["gap_atr_threshold"]

    entries = (is_new_week & condition_a & condition_b).fillna(False).astype(bool)

    n = len(df)
    low = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entries_vals = entries.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not entries_vals[i]:
            continue
        if np.isnan(atr_vals[i]):
            continue

        stop_level = low[i] - stop_mult * atr_vals[i]
        time_exit_idx = min(i + hold_bars, n - 1)
        exit_idx = time_exit_idx

        j = i + 1
        while j <= time_exit_idx:
            if low[j] < stop_level:
                exit_idx = j
                break
            j += 1

        exits_vals[exit_idx] = True

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits