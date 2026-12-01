import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 1, "int"),      # 0 = lunes, 1 = martes (pandas dayofweek)
    "ultimas_n": (2, 40, "int"),       # barras cerradas usadas para el retorno previo
    "hold_bars": (1, 24, "int"),       # barras que se mantiene la posicion
    "max_n": (2, 24, "int"),           # barras previas a la entrada para el techo de salida
}


def indicators(df, dia_entrada, ultimas_n, hold_bars, max_n):
    close = df["close"]

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # ultima barra del dia: se asume convencion de barras 4h alineadas a
    # 00,04,08,12,16,20h -> la barra de 20h cierra el dia calendario.
    # Depende solo del propio timestamp de la barra, nunca de barras futuras.
    is_day_close = (hour == 20).astype(float)

    # retorno de las ultimas_n barras cerradas (solo pasado)
    ret_n = close / close.shift(ultimas_n) - 1.0

    # techo de referencia: maximo de las max_n barras PREVIAS a la barra actual
    # (shift(1) excluye la barra actual, por lo tanto tambien excluye la barra
    # de entrada al construirse la senal de salida)
    rolling_max_prior = close.shift(1).rolling(window=max_n, min_periods=max_n).max()

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday.astype(float)
    out["is_day_close"] = is_day_close
    out["ret_n"] = ret_n
    out["rolling_max_prior"] = rolling_max_prior

    return out


def generate_signals(df, dia_entrada, ultimas_n, hold_bars, max_n):
    ind = indicators(df, dia_entrada, ultimas_n, hold_bars, max_n)

    is_target_day = ind["weekday"] == float(dia_entrada)
    is_day_close = ind["is_day_close"] == 1.0
    weak_prior_week = ind["ret_n"] < 0.0

    entry_trigger = (is_target_day & is_day_close & weak_prior_week).fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    barrier_vals = ind["rolling_max_prior"].to_numpy()
    trigger_vals = entry_trigger.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    barrier_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price_break = (not np.isnan(barrier_level)) and (close_vals[i] > barrier_level)
            time_up = bars_in_trade >= hold_bars
            if price_break or time_up:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                barrier_level = np.nan
            continue

        if trigger_vals[i] and not np.isnan(barrier_vals[i]):
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            barrier_level = barrier_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits