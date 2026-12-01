import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hold_bars": (2, 8, "int"),
    "rango_pct": (20.0, 60.0, "float"),
    "pct_cierre_debil": (30.0, 60.0, "float"),
    "hora_fijacion": (13, 17, "int"),
}


def _prev_day_weak_close(df, pct_cierre_debil):
    """Para cada barra, indica si el DIA CALENDARIO PREVIO (completo) cerro
    en la mitad baja de su propio rango diario. Solo usa informacion de dias
    ya cerrados (shift de un dia calendario completo), nunca de la barra
    actual."""
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).transform("max")
    daily_low = df["low"].groupby(day).transform("min")
    daily_close = df["close"].groupby(day).transform("last")
    daily_range = (daily_high - daily_low).replace(0, np.nan)
    close_pos_pct = (daily_close - daily_low) / daily_range * 100.0

    # Serie diaria unica (un valor por dia) para poder desplazarla un dia
    # completo sin usar informacion del propio dia en curso.
    tmp = pd.DataFrame({"day": day, "close_pos_pct": close_pos_pct})
    daily_unique = tmp.drop_duplicates(subset="day").set_index("day")["close_pos_pct"]
    daily_unique_prev = daily_unique.shift(1)

    prev_close_pos = day.map(daily_unique_prev)
    weak = prev_close_pos <= pct_cierre_debil
    weak = weak.fillna(False)
    return pd.Series(weak.values, index=df.index), pd.Series(prev_close_pos.values, index=df.index)


def indicators(df, hold_bars, rango_pct, pct_cierre_debil, hora_fijacion):
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)  # lunes=0, martes=1
    hour = pd.Series(idx.hour, index=idx)

    prev_close_weak, prev_close_pos_pct = _prev_day_weak_close(df, pct_cierre_debil)

    bar_range = df["high"] - df["low"]
    rolling_rank = bar_range.rolling(window=100, min_periods=20).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    # rango de la barra ANTERIOR ya cerrada, respecto a su propia ventana pasada
    prev_bar_range_rank = rolling_rank.shift(1)

    is_fixing_window = (hour == hora_fijacion)
    is_start_of_week = weekday.isin([0, 1])

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["hour"] = hour
    out["prev_close_pos_pct"] = prev_close_pos_pct
    out["prev_close_weak"] = prev_close_weak.astype(float)
    out["bar_range"] = bar_range
    out["prev_bar_range_rank_pct"] = prev_bar_range_rank
    out["is_fixing_window"] = is_fixing_window.astype(float)
    out["is_start_of_week"] = is_start_of_week.astype(float)
    return out


def generate_signals(df, hold_bars, rango_pct, pct_cierre_debil, hora_fijacion):
    ind = indicators(df, hold_bars, rango_pct, pct_cierre_debil, hora_fijacion)

    weekday_ok = ind["is_start_of_week"] == 1.0
    fixing_ok = ind["is_fixing_window"] == 1.0
    prev_close_weak_ok = ind["prev_close_weak"] == 1.0
    prev_bar_tight_ok = ind["prev_bar_range_rank_pct"] <= rango_pct

    entry_condition = weekday_ok & fixing_ok & prev_close_weak_ok & prev_bar_tight_ok
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_bar_low = np.nan
    bars_since_entry = None

    entry_idx_list = np.where(entry_condition.values)[0]
    n = len(df)
    low_vals = df["low"].values
    close_vals = df["close"].values

    in_position = False
    hold_count = 0
    stop_low = np.nan

    entry_set = set(entry_idx_list.tolist())

    for i in range(n):
        if in_position:
            hold_count += 1
            if low_vals[i] < stop_low or hold_count >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                stop_low = np.nan
                hold_count = 0
            continue

        if i in entry_set:
            entries.iloc[i] = True
            in_position = True
            hold_count = 0
            stop_low = low_vals[i]

    return entries, exits