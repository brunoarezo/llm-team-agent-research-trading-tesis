import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre_max": (0.2, 0.5, "float"),
    "barras_espera": (0, 4, "int"),
    "hold_max": (3, 10, "int"),
}


def indicators(df, pos_cierre_max, barras_espera, hold_max):
    out = pd.DataFrame(index=df.index)

    dates = df.index.normalize()
    day_change = pd.Series(dates, index=df.index).ne(pd.Series(dates, index=df.index).shift(1))

    day_high = df["high"].groupby(dates).transform("max")
    day_low = df["low"].groupby(dates).transform("min")
    day_close_last = df["close"].groupby(dates).transform("last")

    # valores del día previo: se obtienen desplazando por fecha, usando el último valor
    # cerrado de cada día agrupado y después shift(1) a nivel de día.
    daily = pd.DataFrame({
        "high": day_high,
        "low": day_low,
        "close_last": day_close_last,
    })
    daily["date"] = dates
    unique_daily = daily.drop_duplicates(subset="date").set_index("date")

    prev_high = unique_daily["high"].shift(1)
    prev_low = unique_daily["low"].shift(1)
    prev_close = unique_daily["close_last"].shift(1)

    prev_high_aligned = dates.map(prev_high)
    prev_low_aligned = dates.map(prev_low)
    prev_close_aligned = dates.map(prev_close)

    out["prev_high"] = pd.Series(prev_high_aligned, index=df.index)
    out["prev_low"] = pd.Series(prev_low_aligned, index=df.index)
    out["prev_close"] = pd.Series(prev_close_aligned, index=df.index)

    rango_prev = out["prev_high"] - out["prev_low"]
    pos_cierre = (out["prev_close"] - out["prev_low"]) / rango_prev.replace(0, np.nan)
    out["pos_cierre_prev"] = pos_cierre

    out["weekday"] = df.index.weekday
    out["es_martes_jueves"] = out["weekday"].isin([1, 3])

    # contador de barras transcurridas desde la apertura del día actual
    bar_num = df.groupby(dates).cumcount()
    out["bar_num_dia"] = bar_num

    out["es_baja_prev"] = pos_cierre < pos_cierre_max

    return out


def generate_signals(df, pos_cierre_max, barras_espera, hold_max):
    ind = indicators(df, pos_cierre_max, barras_espera, hold_max)

    cond_a = ind["es_baja_prev"].fillna(False)
    cond_b = ind["es_martes_jueves"]
    cond_c = ind["bar_num_dia"] >= barras_espera

    entries = (cond_a & cond_b & cond_c).fillna(False)

    dates = df.index.normalize()
    day_change = pd.Series(dates, index=df.index).ne(pd.Series(dates, index=df.index).shift(1))
    is_last_bar_of_day = day_change.shift(-1).fillna(True)

    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar_count = 0
    prev_low_stop = np.nan

    entries_arr = entries.values
    is_last_arr = is_last_bar_of_day.values
    low_arr = df["low"].values
    prev_low_arr = ind["prev_low"].values

    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            entry_bar_count += 1
            stop_hit = (not np.isnan(prev_low_stop)) and (low_arr[i] < prev_low_stop)
            time_hit = entry_bar_count >= hold_max
            last_bar = is_last_arr[i]
            if stop_hit or time_hit or last_bar:
                exits_arr[i] = True
                in_position = False
                entry_bar_count = 0
                prev_low_stop = np.nan
        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_bar_count = 0
            prev_low_stop = prev_low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits