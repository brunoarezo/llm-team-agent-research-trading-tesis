import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debil": (0.0, 1.0, "float"),  # % de debilidad minima del ultimo dia de la semana previa
    "hold_bars": (1, 26, "int"),          # barras de 15min que se mantiene la posicion (1 dia ~ 26 barras)
    "take": (0.5, 5.0, "float"),          # objetivo de beneficio, en multiplos del ATR de entrada
    "atr_n": (5, 30, "int"),              # barras usadas para el ATR causal
}


def _weekly_reopen_features(df, atr_n):
    idx = df.index
    dates = idx.normalize()

    # Retorno de cada dia de trading: close de la ultima barra / open de la primera barra - 1
    day_open = df.groupby(dates)["open"].transform("first")
    day_close_last = df.groupby(dates)["close"].transform("last")
    day_return = day_close_last / day_open - 1.0

    # Un valor por fecha (no por barra), para poder desplazarlo un dia sin fuga de datos
    daily = pd.DataFrame({"date": dates, "day_return": day_return.values}, index=idx)
    daily_unique = daily.groupby("date")["day_return"].first()
    prev_day_return_by_date = daily_unique.shift(1)
    prev_day_return = pd.Series(dates.map(prev_day_return_by_date), index=idx, dtype=float)

    # Primera barra de cada semana ISO (funciona aunque el lunes sea festivo)
    iso = idx.isocalendar()
    week_key = pd.Series(
        iso["year"].astype(str).values + "-" + iso["week"].astype(str).values, index=idx
    )
    is_first_bar_of_week = week_key.ne(week_key.shift(1))
    is_first_bar_of_week.iloc[0] = False

    # ATR causal (True Range calculado solo con la barra actual y la anterior)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    return prev_day_return, is_first_bar_of_week, atr


def indicators(df, umbral_debil, hold_bars, take, atr_n):
    prev_day_return, is_first_bar_of_week, atr = _weekly_reopen_features(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = prev_day_return
    out["is_first_bar_of_week"] = is_first_bar_of_week.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, umbral_debil, hold_bars, take, atr_n):
    prev_day_return, is_first_bar_of_week, atr = _weekly_reopen_features(df, atr_n)

    umbral = umbral_debil / 100.0
    weak_prev_day = prev_day_return < -umbral
    raw_entry = (is_first_bar_of_week & weak_prev_day).fillna(False)

    n = len(df)
    close = df["close"].values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values
    hold_bars_i = int(hold_bars)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            cum_return = close[i] / entry_price - 1.0
            if entry_price != 0 and not np.isnan(entry_atr):
                take_level = take * (entry_atr / entry_price)
                hit_take = cum_return >= take_level
            else:
                hit_take = False
            hit_hold = bars_held >= hold_bars_i

            if hit_take or hit_hold:
                exits[i] = True
                in_position = False
                entry_i = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and raw_entry_vals[i] and not np.isnan(atr_vals[i]):
            entries[i] = True
            in_position = True
            entry_i = i
            entry_price = close[i]
            entry_atr = atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits