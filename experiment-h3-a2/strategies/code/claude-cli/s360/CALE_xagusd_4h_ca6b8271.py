import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 1, "int"),
    "ma_filtro": (20, 100, "int"),
    "atr_window": (5, 30, "int"),
    "atr_max_mult": (1.2, 3.0, "float"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, dia_entrada, ma_filtro, atr_window, atr_max_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_filtro, min_periods=ma_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    atr_median = atr.expanding(min_periods=atr_window).median()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = weekday == dia_entrada
    prev_weekday = weekday.shift(1)
    is_first_of_day = is_target_day & (prev_weekday != dia_entrada)

    low_prior_window = low.shift(1).rolling(hold_bars, min_periods=hold_bars).min()

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_ratio"] = atr / atr_median
    out["is_first_of_day"] = is_first_of_day.astype(float)
    out["low_prior_window"] = low_prior_window
    return out


def generate_signals(df, dia_entrada, ma_filtro, atr_window, atr_max_mult, hold_bars):
    ind = indicators(df, dia_entrada, ma_filtro, atr_window, atr_max_mult, hold_bars)
    close = df["close"]

    trend_ok = close > ind["ma_filtro"]
    stress_ok = ind["atr_ratio"] <= atr_max_mult
    entry_day = ind["is_first_of_day"] > 0.5

    entries = entry_day & trend_ok & stress_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_prior = ind["low_prior_window"]

    for i in entry_idx:
        time_exit_idx = i + hold_bars
        stop_level = low_prior.iloc[i]

        j_end = min(time_exit_idx, n - 1)
        exited_early = False
        if not np.isnan(stop_level):
            for j in range(i + 1, j_end + 1):
                if close.iloc[j] < stop_level:
                    exits.iloc[j] = True
                    exited_early = True
                    break

        if not exited_early and time_exit_idx < n:
            exits.iloc[time_exit_idx] = True

    entries = entries & ~exits

    return entries, exits