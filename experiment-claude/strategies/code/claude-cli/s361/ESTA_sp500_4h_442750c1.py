import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),         # weekday de la barra de entrada (0=lunes ... 4=viernes)
    "ventana_tendencia": (5, 30, "int"),  # ventana de la media de cierres diarios (en días)
    "hold_days": (1, 5, "int"),           # días hábiles completos hasta la salida programada
    "stop_pct": (0.01, 0.10, "float"),    # stop de salida anticipada
}


def _daily_building_blocks(df):
    """
    Construye, por cada barra de 4h, los agregados del DIA CALENDARIO ANTERIOR
    completo (high_d, low_d, close_d) y la media de esos cierres diarios ya
    desplazados un día. Todo se calcula con shift(1) hacia atrás, nunca hacia
    adelante: en la barra de hoy solo se ve información de días ya cerrados.
    """
    date_key = pd.Series(df.index.date, index=df.index)
    date_key_dt = pd.to_datetime(date_key)

    daily_high = df.groupby(date_key)["high"].max()
    daily_low = df.groupby(date_key)["low"].min()
    daily_close = df.groupby(date_key)["close"].last()

    daily = pd.DataFrame({"high": daily_high, "low": daily_low, "close": daily_close})
    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index()

    # shift(1): el valor alineado al día D es el del día D-1 (completo, cerrado).
    daily_prev = daily.shift(1)

    return date_key_dt, daily_prev


def indicators(df, dia_entrada, ventana_tendencia, hold_days, stop_pct):
    date_key_dt, daily_prev = _daily_building_blocks(df)

    high_d = date_key_dt.map(daily_prev["high"])
    low_d = date_key_dt.map(daily_prev["low"])
    close_d = date_key_dt.map(daily_prev["close"])
    midpoint_d = (high_d + low_d) / 2.0

    # media de los cierres diarios, calculada sobre la propia serie ya
    # desplazada (daily_prev["close"]): cada valor de esa serie representa un
    # día ya cerrado, así que la media rodante no usa información futura.
    sma_daily = daily_prev["close"].rolling(ventana_tendencia, min_periods=ventana_tendencia).mean()
    sma_tendencia = date_key_dt.map(sma_daily)

    # Última barra del día: se determina por la hora de la propia barra
    # (estructura fija de sesión/calendario, igual que el día de la semana),
    # nunca comparando con la barra siguiente (no se usa shift(-1)).
    last_hour = df.index.hour.max()
    is_last_bar = (df.index.hour == last_hour).astype(int)

    weekday = pd.Series(df.index.weekday, index=df.index)

    out = pd.DataFrame(
        {
            "high_d": high_d.values,
            "low_d": low_d.values,
            "close_d": close_d.values,
            "midpoint_d": midpoint_d.values,
            "sma_tendencia": sma_tendencia.values,
            "weekday": weekday.values,
            "is_last_bar": is_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, ventana_tendencia, hold_days, stop_pct):
    ind = indicators(df, dia_entrada, ventana_tendencia, hold_days, stop_pct)

    close_d = ind["close_d"]
    midpoint_d = ind["midpoint_d"]
    sma_tendencia = ind["sma_tendencia"]
    weekday = ind["weekday"]
    is_last_bar = ind["is_last_bar"].astype(bool)
    close = df["close"]

    entry_condition = (
        is_last_bar
        & (weekday == dia_entrada)
        & close_d.notna()
        & sma_tendencia.notna()
        & (close_d < midpoint_d)
        & (close_d > sma_tendencia)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_condition.to_numpy()
    is_last_arr = is_last_bar.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_price = 0.0
    days_since_entry = 0

    for i in range(n):
        if in_position:
            # Salida anticipada por stop, evaluada con el cierre de la barra actual
            # (nunca con información de barras futuras).
            if close_arr[i] < entry_price * (1.0 - stop_pct):
                exits[i] = True
                in_position = False
                continue

            if is_last_arr[i]:
                days_since_entry += 1
                if days_since_entry >= hold_days:
                    exits[i] = True
                    in_position = False
                    continue
        else:
            if entry_cond_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                days_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits