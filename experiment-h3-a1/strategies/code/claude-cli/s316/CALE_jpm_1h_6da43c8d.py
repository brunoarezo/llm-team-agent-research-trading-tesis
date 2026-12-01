import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_thr": (0.005, 0.05, "float"),
    "third_frac": (0.15, 0.5, "float"),
    "hold_bars": (1, 12, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str)


def indicators(df, week_thr, third_frac, hold_bars, take_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    wk = _week_id(df.index)
    wk_ser = pd.Series(wk.values, index=df.index)

    # apertura del lunes (primer valor de open de la semana), disponible ya en curso de la semana
    week_open = open_.groupby(wk_ser).transform("first")

    # retorno acumulado de la semana en curso usando solo barras ya vistas
    week_return = close / week_open - 1.0

    # high/low acumulado de la sesion (dia) en curso, solo con barras ya vistas
    day_id = df.index.normalize()
    day_ser = pd.Series(day_id.values, index=df.index)
    day_high_running = high.groupby(day_ser).cummax()
    day_low_running = low.groupby(day_ser).cummin()

    day_range = day_high_running - day_low_running
    pos_in_range = (close - day_low_running) / day_range.replace(0, np.nan)

    ma_n_fixed = 20
    ma = close.rolling(ma_n_fixed, min_periods=ma_n_fixed).mean()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["week_return"] = week_return
    out["ma"] = ma
    out["day_low_running"] = day_low_running
    out["day_high_running"] = day_high_running
    out["pos_in_range"] = pos_in_range
    out["atr"] = atr
    out["is_friday"] = df.index.dayofweek == 4
    out["weekday"] = df.index.dayofweek
    return out


def generate_signals(df, week_thr, third_frac, hold_bars, take_atr, atr_n):
    ind = indicators(df, week_thr, third_frac, hold_bars, take_atr, atr_n)
    n = len(df)
    close = df["close"]

    is_friday = ind["is_friday"].values
    weekday = ind["weekday"].values

    # ultima barra de la sesion regular del viernes: siguiente barra pertenece
    # a otro dia (o es el final de la serie)
    next_weekday = np.roll(weekday, -1)
    is_last_bar_of_day = weekday != next_weekday
    is_last_bar_of_day[-1] = True

    cond_week = ind["week_return"].values < -week_thr
    cond_ma = close.values < ind["ma"].values
    cond_range = ind["pos_in_range"].values <= third_frac

    valid = ~pd.isna(ind["week_return"].values) & ~pd.isna(ind["ma"].values) & ~pd.isna(ind["pos_in_range"].values)

    entry_trigger = is_friday & is_last_bar_of_day & cond_week & cond_ma & cond_range & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    atr_vals = ind["atr"].values
    close_vals = close.values

    i = 0
    while i < n:
        if entry_trigger[i]:
            entries[i] = True
            entry_close = close_vals[i]
            entry_atr = atr_vals[i]
            target = entry_close + take_atr * entry_atr if not np.isnan(entry_atr) else np.nan

            exit_idx = None
            bars_held = 0
            j = i + 1
            while j < n:
                bars_held += 1
                if not np.isnan(target) and close_vals[j] >= target:
                    exit_idx = j
                    break
                if bars_held >= hold_bars:
                    exit_idx = j
                    break
                j += 1

            if exit_idx is None:
                exit_idx = n - 1

            exits[exit_idx] = True
            i = exit_idx + 1
        else:
            i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits