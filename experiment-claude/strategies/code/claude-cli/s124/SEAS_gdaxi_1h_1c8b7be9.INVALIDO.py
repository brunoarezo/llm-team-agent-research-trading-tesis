import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 4, "int"),
    "stop_atr": (0.3, 3.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _week_id(dt_index):
    iso = dt_index.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).values


def indicators(df, hold_bars, stop_atr, atr_period):
    idx = df.index

    # Identificador de semana natural (ISO) para detectar el corte de semana.
    week_id = pd.Series(_week_id(idx), index=idx)
    # Primera barra de la semana siguiente: comparación solo con la barra
    # anterior (shift positivo, sin mirar al futuro).
    new_week = (week_id != week_id.shift(1)).fillna(False)

    # Hora y día de la semana de cada barra (atributos propios de su propio
    # timestamp, no dependen de ninguna barra futura).
    hour = pd.Series(idx.hour, index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... viernes=4
    # Hora de cierre de la sesión: estructura horaria fija del mercado
    # (no es una estadística sobre precios, solo sobre el reloj de sesión).
    last_hour_of_day = int(hour.max())
    is_last_bar_of_week = (weekday == 4) & (hour == last_hour_of_day)

    # Apertura de la primera barra del día: siempre referencia a una barra
    # igual o anterior dentro del mismo día, nunca futura.
    date_key = idx.normalize()
    day_first_open = df.groupby(date_key)["open"].transform("first")
    friday_session_return = (df["close"] - day_first_open) / day_first_open

    # ATR estándar con datos pasados y presentes únicamente.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=idx)
    out["week_id"] = week_id.astype(float)
    out["new_week"] = new_week.astype(float)
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(float)
    out["friday_session_return"] = friday_session_return
    out["atr"] = atr
    return out


def generate_signals(df, hold_bars, stop_atr, atr_period):
    ind = indicators(df, hold_bars, stop_atr, atr_period)
    n = len(df)

    close = df["close"].values
    atr = ind["atr"].values
    new_week = ind["new_week"].astype(bool).values
    is_last_bar_of_week = ind["is_last_bar_of_week"].astype(bool).values
    friday_return = ind["friday_session_return"].values

    # Entrada: última barra de la semana con sesión de viernes en caída.
    raw_entry = is_last_bar_of_week & (friday_return < 0) & ~np.isnan(atr)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(raw_entry)

    for entry_pos in entry_positions:
        entry_price = close[entry_pos]
        entry_atr = atr[entry_pos]
        if np.isnan(entry_atr):
            continue

        # Reapertura: primera barra de la semana siguiente (evento real y
        # posterior a la entrada, no un dato futuro usado para decidir si
        # entrar).
        reopen_pos = None
        for j in range(entry_pos + 1, n):
            if new_week[j]:
                reopen_pos = j
                break
        if reopen_pos is None:
            continue

        target_exit_pos = min(reopen_pos + hold_bars, n - 1)
        stop_level = entry_price - stop_atr * entry_atr

        # Recorre las barras realmente transcurridas entre la reapertura y
        # la salida objetivo buscando el stop por cierre.
        exit_pos = target_exit_pos
        for j in range(reopen_pos, target_exit_pos + 1):
            if close[j] <= stop_level:
                exit_pos = j
                break

        entries[entry_pos] = True
        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits