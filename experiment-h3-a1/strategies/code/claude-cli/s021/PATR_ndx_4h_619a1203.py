import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hold_bars": (1, 15, "int"),
    "ret_min_pct": (0.0005, 0.03, "float"),
}


def indicators(df, dia_semana, hold_bars, ret_min_pct):
    day = df.index.normalize()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # Apertura del día: primer valor cronológico del grupo -> conocido desde
    # la primera barra del día, no mira al futuro.
    day_open = df.groupby(day)["open"].transform("first")

    # Retorno acumulado del día hasta la barra actual (causal).
    running_day_return = (df["close"] - day_open) / day_open

    # Máximo acumulado dentro del día hasta la barra actual (causal, cummax
    # solo usa filas anteriores del mismo grupo, en orden cronológico).
    running_day_high = df.groupby(day)["high"].cummax()

    day_series = pd.Series(day, index=df.index)
    is_new_day = (day_series != day_series.shift(1)).astype(int)
    is_new_day.iloc[0] = 1

    return pd.DataFrame(
        {
            "weekday": weekday,
            "running_day_return": running_day_return,
            "running_day_high": running_day_high,
            "is_new_day": is_new_day,
        },
        index=df.index,
    )


def generate_signals(df, dia_semana, hold_bars, ret_min_pct):
    ind = indicators(df, dia_semana, hold_bars, ret_min_pct)

    weekday = ind["weekday"]
    running_day_return = ind["running_day_return"]
    is_new_day = ind["is_new_day"].astype(bool)

    # El resultado del día anterior solo se conoce por completo en la
    # primera barra del día siguiente: usamos shift(1), es decir el valor
    # que dejó la ULTIMA barra ya cerrada del día previo. No se mira al
    # futuro en ningún momento.
    prev_weekday = weekday.shift(1)
    prev_day_return = running_day_return.shift(1)

    entries_raw = (
        is_new_day
        & (prev_weekday == dia_semana)
        & (prev_day_return <= -ret_min_pct)
    )
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    day_arr = df.index.normalize().to_numpy()
    entries_raw_arr = entries_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_day = None
    running_max_entry_day = -np.inf
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            # Mientras siga siendo el día de entrada, el máximo de
            # referencia se sigue actualizando con lo visto hasta ahora
            # (causal). Una vez que el día cambia, ese máximo ya quedó
            # fijado con el valor final y conocido del día de entrada.
            if day_arr[t] == entry_day:
                if high[t] > running_max_entry_day:
                    running_max_entry_day = high[t]

            if bars_held >= hold_bars or close[t] > running_max_entry_day:
                exits[t] = True
                in_position = False
        else:
            if entries_raw_arr[t]:
                entries[t] = True
                in_position = True
                entry_day = day_arr[t]
                running_max_entry_day = high[t]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits