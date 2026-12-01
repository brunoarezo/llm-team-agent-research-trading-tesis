import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (8, 11, "int"),
    "hold_bars": (2, 10, "int"),
    "atr_n": (5, 30, "int"),
    "atr_pct_max": (0.80, 0.99, "float"),
}


def _monday_close_ret_and_low(df):
    """
    Para cada barra, calcula:
      - ret_lunes: retorno (cierre_lunes/apertura_lunes - 1) del ÚLTIMO
        lunes YA CERRADO (es decir, de una semana ISO estrictamente anterior
        a la semana de la barra actual). Nunca usa datos del lunes en curso.
      - monday_low: mínimo de ese mismo lunes ya cerrado.
    Todo se calcula desplazando la información un día calendario hacia
    adelante (asignándola solo a partir del día siguiente al lunes), de modo
    que en ninguna barra del propio lunes se disponga ya de su cierre.
    """
    idx = df.index
    day = idx.normalize()
    dow = idx.dayofweek  # Monday=0
    iso_year = idx.isocalendar().year.values
    iso_week = idx.isocalendar().week.values
    week_key = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)

    is_monday = dow == 0

    # Open/close/low por barra, usados solo dentro del propio lunes
    open_ = df["open"].values
    close_ = df["close"].values
    low_ = df["low"].values

    n = len(df)
    monday_open = np.full(n, np.nan)
    monday_close = np.full(n, np.nan)
    monday_low = np.full(n, np.nan)

    # Recorremos agrupando por (week_key) solo para barras de lunes,
    # acumulando de forma causal (sin mirar el futuro dentro del propio día).
    cur_week = None
    cur_open = np.nan
    cur_close = np.nan
    cur_low = np.inf
    finished_week = None
    finished_open = np.nan
    finished_close = np.nan
    finished_low = np.nan

    ret_lunes_arr = np.full(n, np.nan)
    monday_low_arr = np.full(n, np.nan)

    for i in range(n):
        wk = week_key[i]

        # Si cambiamos de semana ISO, el lunes de la semana anterior (si
        # existia) queda definitivamente cerrado y pasa a ser "finished".
        if cur_week is not None and wk != cur_week:
            finished_week = cur_week
            finished_open = cur_open
            finished_close = cur_close
            finished_low = cur_low
            cur_week = None
            cur_open = np.nan
            cur_close = np.nan
            cur_low = np.inf

        if is_monday[i]:
            if cur_week != wk:
                cur_week = wk
                cur_open = open_[i]
                cur_close = close_[i]
                cur_low = low_[i]
            else:
                cur_close = close_[i]
                if low_[i] < cur_low:
                    cur_low = low_[i]

        # El valor expuesto en la barra i es siempre el del lunes YA
        # finalizado (semana estrictamente anterior), nunca el del lunes
        # en curso (aunque i sea del propio lunes o de martes en adelante
        # antes de que se haya "cerrado" formalmente el cambio de semana).
        if finished_week is not None:
            if finished_open != 0 and not np.isnan(finished_open):
                ret_lunes_arr[i] = finished_close / finished_open - 1.0
            monday_low_arr[i] = finished_low

    return pd.Series(ret_lunes_arr, index=idx), pd.Series(monday_low_arr, index=idx)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hold_bars, atr_n, atr_pct_max):
    idx = df.index
    dow = idx.dayofweek

    ret_lunes, monday_low = _monday_close_ret_and_low(df)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Percentil causal del ATR dentro de su propia ventana histórica
    # (atr_n*5 barras), usando solo datos pasados y presentes.
    window_pct = atr_n * 5
    atr_pctile = atr.rolling(window=window_pct, min_periods=window_pct).apply(
        lambda x: (x <= x[-1]).sum() / len(x), raw=True
    )

    is_tuesday = pd.Series(dow == 1, index=idx)
    hour_of_day = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["ret_lunes"] = ret_lunes
    out["monday_low"] = monday_low
    out["atr"] = atr
    out["atr_pctile"] = atr_pctile
    out["is_tuesday"] = is_tuesday
    out["hour_of_day"] = hour_of_day
    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, atr_pct_max):
    ind = indicators(df, hora_entrada, hold_bars, atr_n, atr_pct_max)

    idx = df.index
    n = len(df)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    dow = idx.dayofweek
    hour = idx.hour
    day_norm = idx.normalize()

    ret_lunes = ind["ret_lunes"].values
    monday_low = ind["monday_low"].values
    atr_pctile = ind["atr_pctile"].values

    is_tuesday = (dow == 1)
    # Primera barra de cada dia (para detectar "primera barra del martes
    # con hora >= hora_entrada")
    is_first_bar_of_day_at_or_after_hour = (hour >= hora_entrada)

    # Para evitar disparar en cada barra >= hora_entrada del martes,
    # marcamos solo la PRIMERA barra de cada dia martes que cumple hora>=hora_entrada.
    day_change = np.concatenate(([True], day_norm.values[1:] != day_norm.values[:-1]))

    triggered_today = False
    current_day = None

    in_position = False
    entry_i = None

    for i in range(n):
        if day_change[i]:
            current_day = day_norm[i]
            triggered_today = False

        cond_valid = (not np.isnan(ret_lunes[i])) and (not np.isnan(atr_pctile[i]))
        cond_entry = (
            is_tuesday[i]
            and is_first_bar_of_day_at_or_after_hour[i]
            and (not triggered_today)
            and (not in_position)
            and cond_valid
            and (ret_lunes[i] < 0.0)
            and (atr_pctile[i] < atr_pct_max)
        )

        if cond_entry:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            triggered_today = True
            continue

        if in_position:
            bars_held = i - entry_i
            # Invalidacion: precio cae por debajo del minimo de la sesion
            # del lunes de referencia (mismo valor causal usado en la entrada)
            invalidated = (not np.isnan(monday_low[i])) and (df["close"].iloc[i] < monday_low[i])
            # Salida por tiempo, o fin de sesion del martes (cambio de dia
            # o deja de ser martes), o invalidacion
            end_of_tuesday = day_change[i] and (i > 0)
            time_exit = bars_held >= hold_bars

            if invalidated or time_exit or end_of_tuesday:
                exits.iloc[i] = True
                in_position = False
                entry_i = None

    return entries, exits