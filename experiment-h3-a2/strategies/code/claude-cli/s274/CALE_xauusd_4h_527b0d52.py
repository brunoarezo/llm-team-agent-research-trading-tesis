import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "hold_bars": (3, 15, "int"),
    "stop_k": (1.0, 4.0, "float"),
    "gap_tol": (-1.0, 1.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _weekday_first_bar_mask(df):
    day = pd.Series(df.index.dayofweek, index=df.index)
    date = pd.Series(df.index.date, index=df.index)
    is_new_day = date != date.shift(1)
    is_monday_first = is_new_day & (day == 0)
    is_tuesday_first = is_new_day & (day == 1)
    return is_monday_first, is_tuesday_first


def _friday_last_close(df):
    day = pd.Series(df.index.dayofweek, index=df.index)
    date = pd.Series(df.index.date, index=df.index)
    is_friday = day == 4
    friday_close = df["close"].where(is_friday)
    # último close de viernes conocido hasta la barra actual (incluida),
    # luego se desplaza una barra para que solo use info cerrada previa
    last_friday_close = friday_close.ffill()
    return last_friday_close


def indicators(df, trend_n, hold_bars, stop_k, gap_tol, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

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

    last_friday_close_raw = _friday_last_close(df)
    # usar el último close de viernes conocido en la barra ANTERIOR
    # (evita usar el propio close de la barra actual si fuese viernes)
    last_friday_close = last_friday_close_raw.shift(1)

    is_monday_first, is_tuesday_first = _weekday_first_bar_mask(df)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["last_friday_close"] = last_friday_close
    out["is_monday_first_bar"] = is_monday_first
    out["is_tuesday_first_bar"] = is_tuesday_first
    out["gap_threshold"] = last_friday_close + gap_tol
    out["above_trend"] = close > sma_trend
    return out


def generate_signals(df, trend_n, hold_bars, stop_k, gap_tol, atr_n):
    ind = indicators(df, trend_n, hold_bars, stop_k, gap_tol, atr_n)
    close = df["close"]

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["last_friday_close"].notna()

    is_first_bar_of_week = ind["is_monday_first_bar"] | ind["is_tuesday_first_bar"]

    no_strong_gap_up = close < ind["gap_threshold"]
    above_trend = ind["above_trend"]

    entries = valid & is_first_bar_of_week & no_strong_gap_up & above_trend
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            continue
        stop_price = entry_price - stop_k * entry_atr

        exit_pos = min(i + hold_bars, n - 1)
        stop_hit_pos = None
        for j in range(i + 1, exit_pos + 1):
            if close_vals[j] < stop_price:
                stop_hit_pos = j
                break

        final_exit_pos = stop_hit_pos if stop_hit_pos is not None else exit_pos
        exits.iloc[final_exit_pos] = True

    return entries, exits