import pandas as pd
import numpy as np

PARAM_SPACE = {
    "b_atr": (0.1, 0.6, "float"),
    "w_exit": (2, 6, "int"),
    "s_atr": (1.0, 4.0, "float"),
    "hold_mult": (1, 3, "int"),
}


def _atr(df, n=48):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, b_atr, w_exit, s_atr, hold_mult):
    hour = df.index.hour
    broker_day = df.index.normalize()

    atr48 = _atr(df, 48)

    # Techo de la ventana europea (horas 10..15) del mismo dia de broker,
    # construido SOLO con barras ya cerradas (shift(1) sobre el high).
    eu_window = df["high"].where((hour >= 10) & (hour <= 15))
    eu_window_by_day = eu_window.groupby(broker_day)

    # Maximo acumulado de la ventana europea dentro del dia, usando solo
    # observaciones ya cerradas (no incluye la barra actual).
    eu_running_max = eu_window_by_day.cummax()
    eu_level_closed = eu_running_max.shift(1)
    # Una vez pasada la ventana europea (hour > 15), el nivel queda fijo:
    # el ultimo maximo acumulado conocido para ese dia, propagado hacia
    # adelante solo dentro del mismo dia de broker.
    eu_level = eu_level_closed.groupby(broker_day).ffill()

    threshold = eu_level + b_atr * atr48

    # Salida estructural: minimo de los low de las ultimas w_exit barras
    # ya cerradas (no incluye la barra actual).
    struct_exit_level = df["low"].rolling(w_exit, min_periods=w_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr48"] = atr48
    out["eu_level"] = eu_level
    out["threshold"] = threshold
    out["struct_exit_level"] = struct_exit_level
    out["hour"] = hour
    return out


def generate_signals(df, b_atr, w_exit, s_atr, hold_mult):
    ind = indicators(df, b_atr, w_exit, s_atr, hold_mult)
    hour = ind["hour"]
    broker_day = df.index.normalize()
    n = len(df)

    close = df["close"].values
    threshold = ind["threshold"].values
    struct_exit_level = ind["struct_exit_level"].values
    atr48 = ind["atr48"].values
    hour_vals = hour.values
    day_vals = broker_day.values

    ny_window = (hour_vals >= 16) & (hour_vals <= 22)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    entered_today = False
    current_day = None
    hold_budget_bars = hold_mult * 7

    for i in range(n):
        if current_day is None or day_vals[i] != current_day:
            current_day = day_vals[i]
            entered_today = False

        valid_cond = (
            ny_window[i]
            and not np.isnan(threshold[i])
            and not np.isnan(atr48[i])
            and close[i] > threshold[i]
        )

        if in_position:
            bars_held = i - entry_idx
            cond_struct = (
                not np.isnan(struct_exit_level[i]) and close[i] < struct_exit_level[i]
            )
            cond_stop = (
                not np.isnan(atr48[i])
                and close[i] <= entry_price - s_atr * atr48[i]
            )
            cond_time = bars_held >= hold_budget_bars

            should_exit = cond_struct or cond_stop or cond_time

            if should_exit:
                if hour_vals[i] == 0:
                    # Barra 00:00 no operable: se diferirá la salida a la
                    # barra 01:00 (se marca para forzar en el siguiente paso).
                    pass
                else:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_idx = -1
            elif hour_vals[i] == 1 and i > 0 and not in_position:
                pass
        else:
            if not entered_today and valid_cond and hour_vals[i] != 0:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
                entered_today = True

    # Manejo diferido de salidas que caen en la barra 00:00: si la barra
    # 00:00 cumplia condicion de salida pero no se pudo ejecutar, forzar
    # la salida en la siguiente barra (01:00). Se recalcula en una
    # segunda pasada usando el estado de posicion real.
    entries2 = np.zeros(n, dtype=bool)
    exits2 = np.zeros(n, dtype=bool)
    in_position = False
    entry_price = np.nan
    entry_idx = -1
    entered_today = False
    current_day = None
    pending_forced_exit = False

    for i in range(n):
        if current_day is None or day_vals[i] != current_day:
            current_day = day_vals[i]
            entered_today = False

        if pending_forced_exit and in_position:
            exits2[i] = True
            in_position = False
            entry_price = np.nan
            entry_idx = -1
            pending_forced_exit = False
            continue

        valid_cond = (
            ny_window[i]
            and not np.isnan(threshold[i])
            and not np.isnan(atr48[i])
            and close[i] > threshold[i]
        )

        if in_position:
            bars_held = i - entry_idx
            cond_struct = (
                not np.isnan(struct_exit_level[i]) and close[i] < struct_exit_level[i]
            )
            cond_stop = (
                not np.isnan(atr48[i])
                and close[i] <= entry_price - s_atr * atr48[i]
            )
            cond_time = bars_held >= hold_budget_bars

            should_exit = cond_struct or cond_stop or cond_time

            if should_exit:
                if hour_vals[i] == 0:
                    pending_forced_exit = True
                else:
                    exits2[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_idx = -1
        else:
            if not entered_today and valid_cond and hour_vals[i] != 0:
                entries2[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
                entered_today = True

    entries_s = pd.Series(entries2, index=df.index)
    exits_s = pd.Series(exits2, index=df.index)
    return entries_s, exits_s