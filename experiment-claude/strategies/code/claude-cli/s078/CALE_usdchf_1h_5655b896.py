import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (17, 22, "int"),
    "hold_bars": (6, 48, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (7, 28, "int"),
    "min_ret_neg": (-0.01, -0.0005, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_cierre, hold_bars, stop_atr, atr_n, min_ret_neg):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 4=viernes, 5=sabado, 6=domingo
    hour = idx.hour

    # Marca si la barra actual es la última barra del viernes antes/igual a hora_cierre
    is_friday = dow == 4
    at_close_hour = hour == hora_cierre

    # próxima barra: si cambia de día o pasa la hora de cierre, esta es la "última" del viernes
    next_dow = pd.Series(dow, index=idx).shift(-0)  # placeholder, no futuro usado abajo
    # Para detectar la última barra <= hora_cierre del viernes sin mirar al futuro,
    # usamos: es viernes, hora == hora_cierre (o la mayor hora disponible ese día
    # aproximada por igualdad directa con el parámetro).
    friday_close_bar = is_friday & at_close_hour

    # Retorno de la semana en curso hasta la barra actual (desde el primer bar del lunes)
    week_id = idx.isocalendar().year.astype(str) + "-" + idx.isocalendar().week.astype(str)
    week_id = pd.Series(week_id.values, index=idx)
    close = df["close"]
    week_first_close = close.groupby(week_id).transform("first")
    week_return = close / week_first_close - 1.0

    atr = _atr(df, atr_n)

    # Es lunes (o domingo si existe barra) y es la primera barra de la semana -> reapertura
    is_sunday = dow == 6
    is_monday = dow == 0
    is_week_start_session = is_sunday | is_monday
    # primera barra de la semana en los datos (reapertura)
    is_first_of_week = week_id != week_id.shift(1)
    reopen_bar = is_week_start_session & is_first_of_week

    out = pd.DataFrame(index=idx)
    out["friday_close_bar"] = friday_close_bar.astype(float)
    out["week_return"] = week_return
    out["atr"] = atr
    out["reopen_bar"] = reopen_bar.astype(float)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, hora_cierre, hold_bars, stop_atr, atr_n, min_ret_neg):
    ind = indicators(df, hora_cierre, hold_bars, stop_atr, atr_n, min_ret_neg)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    friday_close_bar = ind["friday_close_bar"].astype(bool).values
    week_return = ind["week_return"].values
    reopen_bar = ind["reopen_bar"].astype(bool).values
    atr = ind["atr"].values
    low = df["low"].values
    high = df["high"].values
    close = df["close"].values

    # Condición de entrada: última barra del viernes a hora_cierre, retorno semanal negativo
    raw_entry = friday_close_bar & (week_return < min_ret_neg) & ~np.isnan(week_return)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    bars_since_reopen = -1
    reopened = False

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_atr = atr[i] if not np.isnan(atr[i]) else 0.0
                reopened = False
                bars_since_reopen = -1
        else:
            # actualizar contador solo después de reabrir (domingo/lunes)
            if reopen_bar[i] and not reopened:
                reopened = True
                bars_since_reopen = 0
            elif reopened:
                bars_since_reopen += 1

            stop_level = entry_low - stop_atr * entry_atr
            hit_stop = close[i] < stop_level

            time_exit = reopened and (bars_since_reopen >= hold_bars)

            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                reopened = False
                bars_since_reopen = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits