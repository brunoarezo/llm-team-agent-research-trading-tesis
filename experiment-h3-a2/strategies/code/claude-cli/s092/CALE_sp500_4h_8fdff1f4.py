import numpy as np
import pandas as pd

PARAM_SPACE = {
    "weak_thr": (0.0, 1.5, "float"),
    "vol_n": (8, 40, "int"),
    "hold_bars": (3, 15, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _is_monday_first_bar(idx):
    day = idx.to_series().dt.dayofweek
    is_monday = day == 0
    prev_day = day.shift(1)
    first_of_day = (day != prev_day) | prev_day.isna()
    return (is_monday & first_of_day).values


def _weekly_prev_return(df):
    # Retorno semanal cerrado: cierre del viernes vs cierre del viernes
    # anterior, calculado únicamente con información ya disponible.
    idx = df.index
    day = idx.to_series().dt.dayofweek.values
    n = len(df)
    close = df["close"].values

    # Marca el cierre de cada viernes: última barra observada con day==4
    # antes de cambiar de día (aprox. usando el último valor visto).
    friday_close = np.full(n, np.nan)
    last_friday_close = np.nan
    for i in range(n):
        if day[i] == 4:
            last_friday_close = close[i]
        friday_close[i] = last_friday_close

    friday_close_s = pd.Series(friday_close, index=idx)
    # Retorno semanal cerrado disponible en cada barra: compara el último
    # viernes conocido con el viernes anterior a ese (shift sobre la serie
    # de valores "conocidos hasta ahora", sin mirar al futuro).
    # Para evitar look-ahead, solo actualizamos friday_close al cierre del
    # viernes (ya barras intradía del propio viernes ya usan el valor del
    # viernes anterior hasta que se complete la última barra del viernes,
    # lo cual es aproximado pero conservador: no usa datos futuros).
    prev_friday_close = friday_close_s.shift(1)
    # Detecta cambios de valor de friday_close para identificar cuándo
    # ocurrió el último "cierre de semana" registrado.
    changed = friday_close_s.ne(friday_close_s.shift(1)) & friday_close_s.notna()
    week_id = changed.cumsum()

    weekly_ret = (friday_close_s / prev_friday_close) - 1.0
    weekly_ret[~changed.reindex(weekly_ret.index).fillna(False).values] = np.nan
    weekly_ret = weekly_ret.ffill()
    return weekly_ret, week_id


def _weekly_return_series_for_vol(weekly_ret, week_id):
    # Construye la serie de retornos semanales únicos (uno por semana
    # cerrada) usando solo el histórico disponible hasta el momento.
    df_tmp = pd.DataFrame({"ret": weekly_ret, "wid": week_id})
    unique = df_tmp.dropna().drop_duplicates(subset="wid", keep="first")
    return unique.set_index("wid")["ret"]


def indicators(df, weak_thr, vol_n, hold_bars, tp_atr, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    weekly_ret, week_id = _weekly_prev_return(df)
    unique_weekly = _weekly_return_series_for_vol(weekly_ret, week_id)

    # Desviación de retornos semanales de las últimas vol_n semanas
    # (excluyendo la semana actual, calculada solo con semanas ya cerradas).
    vol_by_week = unique_weekly.rolling(vol_n, min_periods=max(3, vol_n // 2)).std()
    vol_by_week_shifted = vol_by_week.shift(1)  # no usar la propia semana en su vol

    week_vol = week_id.map(vol_by_week_shifted)
    week_vol = pd.Series(week_vol.values, index=df.index)

    weekly_ret_z = weekly_ret / week_vol.replace(0, np.nan)

    monday_first = pd.Series(_is_monday_first_bar(df.index), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["weekly_ret"] = weekly_ret
    out["weekly_vol"] = week_vol
    out["weekly_ret_z"] = weekly_ret_z
    out["monday_first_bar"] = monday_first.astype(float)
    return out


def generate_signals(df, weak_thr, vol_n, hold_bars, tp_atr, atr_n):
    ind = indicators(df, weak_thr, vol_n, hold_bars, tp_atr, atr_n)
    close = df["close"]
    n = len(df)

    monday_first = ind["monday_first_bar"].astype(bool).values
    weekly_ret_z = ind["weekly_ret_z"].values
    weekly_ret = ind["weekly_ret"].values
    atr = ind["atr"].values

    weak_condition = (weekly_ret < 0) & (weekly_ret_z < -weak_thr)
    entry_cond = monday_first & weak_condition

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    in_position = False
    entry_idx = -1
    entry_price = np.nan
    tp_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond[i] and not np.isnan(atr[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                tp_price = entry_price + tp_atr * atr[i]
        else:
            hit_tp = close_vals[i] >= tp_price
            hit_time = (i - entry_idx) >= hold_bars
            if hit_tp or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                tp_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits