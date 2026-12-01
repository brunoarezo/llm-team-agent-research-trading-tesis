import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 200, "int"),
    "n_atr": (5, 30, "int"),
    "umbral_extremo": (0.0, 3.0, "float"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _session_structure(df):
    """Identifica la barra de apertura y la barra de cierre de cada sesión
    diaria usando exclusivamente la hora de la PRIMERA fila del histórico
    (constante fija, conocida desde el inicio) y la fecha de cada barra
    comparada solo con la fecha de la barra anterior. No se usa ninguna
    fecha/hora posterior a la barra actual."""
    idx = df.index
    dates = pd.Series(idx.date, index=idx)
    prev_dates = dates.shift(1)
    first_bar_of_day = dates.ne(prev_dates)

    hours = pd.Series(idx.hour, index=idx)
    opening_hour = int(hours.iloc[0])
    closing_hour = (opening_hour - 4) % 24
    last_bar_of_day = hours == closing_hour

    day_group = first_bar_of_day.cumsum()
    return first_bar_of_day, last_bar_of_day, day_group


def indicators(df, n_trend, n_atr, umbral_extremo, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    first_bar_of_day, last_bar_of_day, day_group = _session_structure(df)

    day_open = open_.groupby(day_group).transform("first")

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    session_return_atr = (close - day_open) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["day_open"] = day_open
    out["session_return_atr"] = session_return_atr
    out["first_bar_of_day"] = first_bar_of_day.astype(float)
    out["last_bar_of_day"] = last_bar_of_day.astype(float)
    return out


def generate_signals(df, n_trend, n_atr, umbral_extremo, stop_atr):
    ind = indicators(df, n_trend, n_atr, umbral_extremo, stop_atr)

    close = df["close"]
    low = df["low"]

    trend_ok = close > ind["sma_trend"]
    extreme_ok = ind["session_return_atr"] <= umbral_extremo
    last_bar_of_day = ind["last_bar_of_day"] > 0.5
    first_bar_of_day = ind["first_bar_of_day"] > 0.5

    entries_raw = (
        last_bar_of_day
        & trend_ok
        & extreme_ok
        & ind["atr"].notna()
        & ind["sma_trend"].notna()
    ).values
    exits_scheduled = first_bar_of_day.values

    close_arr = close.values
    low_arr = low.values
    atr_arr = ind["atr"].values

    n = len(df)
    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    pos_open = False
    entry_price = np.nan
    entry_atr = np.nan

    for t in range(n):
        # 1) evaluar salida (stop intrabarra o cierre programado en la
        #    primera barra de la sesión siguiente) usando solo datos de
        #    la barra t y del estado abierto en barras anteriores.
        if pos_open:
            stop_level = entry_price - stop_atr * entry_atr
            if low_arr[t] <= stop_level:
                exits_final[t] = True
                pos_open = False
            elif exits_scheduled[t]:
                exits_final[t] = True
                pos_open = False

        # 2) evaluar entrada al cierre de la barra t (última barra de la
        #    sesión europea), solo si no hay posición abierta.
        if (not pos_open) and entries_raw[t]:
            entries_final[t] = True
            pos_open = True
            entry_price = close_arr[t]
            entry_atr = atr_arr[t]

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)
    return entries, exits