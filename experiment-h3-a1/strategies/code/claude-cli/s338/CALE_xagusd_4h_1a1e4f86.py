import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "lookback_days": (2, 10, "int"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "bars_per_day": (2, 12, "int"),
}


def _daily_close_and_high(df, bars_per_day):
    # Aproxima el cierre y el máximo "del día hábil" agrupando por bloques
    # de `bars_per_day` barras consecutivas dentro del propio timeframe
    # intradía, sin usar información futura: cada bloque se identifica por
    # posición entera (floor de índice / bars_per_day), lo que es equivalente
    # a agrupar por día calendario si el timeframe es regular.
    day_id = pd.Series(np.arange(len(df)) // bars_per_day, index=df.index)
    daily_close = df["close"].groupby(day_id).transform("last")
    daily_high = df["high"].groupby(day_id).transform("max")
    is_first_bar_of_day = day_id != day_id.shift(1)
    return day_id, daily_close, daily_high, is_first_bar_of_day


def indicators(df, entry_dow, lookback_days, ma_len, hold_bars, bars_per_day):
    day_id, daily_close, daily_high, is_first_bar_of_day = _daily_close_and_high(
        df, bars_per_day
    )

    # Serie de cierres diarios únicos (uno por día, en orden), usada para
    # comparar el cierre del día anterior contra el cierre de N días atrás.
    unique_days = day_id.drop_duplicates()
    close_per_day = daily_close.groupby(day_id).last()
    close_per_day = close_per_day.reindex(unique_days.values)

    prev_day_close_by_day = close_per_day.shift(1)
    lookback_close_by_day = close_per_day.shift(1 + lookback_days)

    # Mapea esos valores diarios de vuelta a cada barra según su day_id.
    prev_day_close = day_id.map(prev_day_close_by_day)
    lookback_close = day_id.map(lookback_close_by_day)

    prev_day_high_by_day = daily_high.groupby(day_id).last().shift(1)
    prev_day_high = day_id.map(prev_day_high_by_day)

    ma = df["close"].rolling(window=ma_len, min_periods=ma_len).mean()
    ma_prev_day_by_day = ma.groupby(day_id).last().shift(1)
    ma_prev_day = day_id.map(ma_prev_day_by_day)

    weekday = df.index.to_series().dt.dayofweek

    out = pd.DataFrame(index=df.index)
    out["prev_day_close"] = prev_day_close
    out["lookback_close"] = lookback_close
    out["prev_day_high"] = prev_day_high
    out["ma_prev_day"] = ma_prev_day
    out["weekday"] = weekday
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["day_id"] = day_id
    return out


def generate_signals(df, entry_dow, lookback_days, ma_len, hold_bars, bars_per_day):
    ind = indicators(df, entry_dow, lookback_days, ma_len, hold_bars, bars_per_day)

    weak_prior_week = ind["prev_day_close"] < ind["lookback_close"]
    below_ma = ind["prev_day_close"] < ind["ma_prev_day"]
    is_entry_dow = ind["weekday"] == entry_dow

    valid_data = (
        ind["prev_day_close"].notna()
        & ind["lookback_close"].notna()
        & ind["ma_prev_day"].notna()
    )

    entries = (
        ind["is_first_bar_of_day"]
        & is_entry_dow
        & weak_prior_week
        & below_ma
        & valid_data
    )
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    prev_day_high_arr = ind["prev_day_high"].to_numpy()
    close_arr = df["close"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_since_entry = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_time_stop = bars_since_entry >= hold_bars
            hit_price_stop = (
                not np.isnan(stop_level) and close_arr[i] > stop_level
            )
            if hit_time_stop or hit_price_stop:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                stop_level = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            bars_since_entry = 0
            stop_level = prev_day_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits