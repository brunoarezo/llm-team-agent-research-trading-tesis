import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),     # dia de la semana objetivo: 0=lunes ... 4=viernes (foco en 1=martes, 2=miercoles)
    "tendencia_n": (10, 100, "int"),   # barras de la media movil de tendencia (4h) -> filtro de regimen
    "hold_bars": (1, 20, "int"),       # barras que se mantiene la posicion tras la entrada
}


def indicators(df, dia_objetivo, tendencia_n, hold_bars):
    close = df["close"]

    # Media movil de tendencia, causal: solo usa el cierre de la barra actual y anteriores
    trend_sma = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    # Fecha del calendario de cada barra (solo con datos ya conocidos)
    bar_date = pd.Series(df.index.date, index=df.index)
    # Primera barra cerrada de cada dia = proxy de "inicio de sesion europea"
    is_first_bar_of_day = (bar_date != bar_date.shift(1)).astype(int)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = (dow == dia_objetivo).astype(int)

    close_above_trend = (close > trend_sma).astype(float)

    out = pd.DataFrame(
        {
            "trend_sma": trend_sma,
            "is_first_bar_of_day": is_first_bar_of_day,
            "dayofweek": dow.astype(float),
            "is_target_day": is_target_day,
            "close_above_trend": close_above_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_objetivo, tendencia_n, hold_bars):
    ind = indicators(df, dia_objetivo, tendencia_n, hold_bars)

    close = df["close"].values
    trend = ind["trend_sma"].values
    first_of_day = ind["is_first_bar_of_day"].values == 1
    target_day = ind["is_target_day"].values == 1
    trend_ok = ~np.isnan(trend)

    # Candidata de entrada: primera barra del dia objetivo (martes/miercoles segun el parametro),
    # con cierre por encima de la media de tendencia
    candidate = first_of_day & target_day & trend_ok & (close > trend)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_regimen = trend_ok[i] and (close[i] < trend[i])
            if bars_held >= hold_bars or stop_regimen:
                exits[i] = True
                in_position = False

        if (not in_position) and candidate[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s