import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),     # 0=lunes ... 4=viernes (dia de vencimiento semanal)
    "hora_entrada": (17, 20, "int"),   # hora UTC de la barra de entrada (tramo final de sesion US)
    "hold_bars": (1, 4, "int"),        # barras hasta el cierre de sesion
    "stop_atr": (0.5, 4.0, "float"),   # multiplo de ATR para el stop
    "atr_n": (5, 30, "int"),           # periodo del ATR
}


def indicators(df, dia_objetivo, hora_entrada, hold_bars, stop_atr, atr_n):
    idx = df.index
    session_date = idx.normalize()
    session_date_s = pd.Series(session_date, index=df.index)

    # apertura de la sesion americana: primer "open" observado ese dia calendario
    session_open = df.groupby(session_date)["open"].transform("first")

    prev_close = df["close"].shift(1)
    prev_date = session_date_s.shift(1)
    same_session = session_date_s == prev_date

    # retorno acumulado de la sesion hasta el cierre de la barra previa
    cum_return_prev = (prev_close - session_open) / session_open
    cum_return_prev = cum_return_prev.where(same_session)

    # true range / ATR calculados solo con datos ya cerrados
    high_low = df["high"] - df["low"]
    high_pc = (df["high"] - prev_close).abs()
    low_pc = (df["low"] - prev_close).abs()
    tr = pd.concat([high_low, high_pc, low_pc], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)  # ATR conocido al abrir la barra actual

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["cum_return_prev"] = cum_return_prev
    out["atr_prev"] = atr_prev
    out["dow"] = idx.dayofweek
    out["hour"] = idx.hour
    return out


def generate_signals(df, dia_objetivo, hora_entrada, hold_bars, stop_atr, atr_n):
    ind = indicators(df, dia_objetivo, hora_entrada, hold_bars, stop_atr, atr_n)

    entry_candidate = (
        (ind["dow"] == dia_objetivo)
        & (ind["hour"] == hora_entrada)
        & (ind["cum_return_prev"] > 0)
        & ind["atr_prev"].notna()
    )

    n = len(df)
    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    atr_prev_arr = ind["atr_prev"].to_numpy()
    cand_arr = entry_candidate.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_i = -1
                stop_level = -np.inf
                continue

        if (not in_position) and cand_arr[i]:
            entries[i] = True
            in_position = True
            entry_i = i
            stop_level = open_arr[i] - stop_atr * atr_prev_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits