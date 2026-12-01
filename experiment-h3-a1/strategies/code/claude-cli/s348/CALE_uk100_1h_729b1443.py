import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 2, "int"),
    "exit_dow": (2, 4, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "ventana_atr": (5, 30, "int"),
}


def indicators(df, entry_dow, exit_dow, stop_atr, ventana_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dow"] = dow
    return out


def generate_signals(df, entry_dow, exit_dow, stop_atr, ventana_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_last_bar_of_day = dow != dow.shift(-0)  # placeholder, replaced below

    # Detectar la última barra de cada día de sesión: el día cambia en la
    # siguiente barra (usamos el día futuro inmediato solo para marcar un
    # cambio de fecha, lo cual es información ya observable en la barra
    # actual una vez cerrada -> en su lugar usamos el cambio respecto a la
    # barra siguiente calculado de forma causal: marcamos como "última barra
    # del día" aquella cuyo dia difiere del dia de la barra anterior leído
    # hacia adelante no es válido. Usamos un enfoque causal real: la última
    # barra observada de cada día se conoce solo al llegar la primera barra
    # del día siguiente, así que marcamos la señal en esa primera barra del
    # día siguiente, referenciando valores ya cerrados del día anterior.
    date_series = pd.Series(df.index.date, index=df.index)
    new_day = date_series != date_series.shift(1)

    # Entradas: primera barra del día siguiente al día de entrada deseado
    # (confirmando así que la barra de cierre de ese día ya quedó formada),
    # usando el cierre ya observado (prev_close) como precio de referencia
    # para el filtro, y ejecutando con el open/close actual del contrato de
    # señales (el motor de backtest se encarga del precio de ejecución).
    prev_dow = dow.shift(1)
    entries = new_day & (prev_dow == entry_dow)

    exits_calendar = new_day & (prev_dow == exit_dow)

    # Salida de emergencia por stop ATR: se evalúa barra a barra desde que
    # hay una entrada activa. Construimos un precio de referencia de entrada
    # (el cierre de la barra anterior a la señal de entrada, que es el cierre
    # del martes) propagado hacia adelante solo mientras la posición está
    # conceptualmente abierta entre señales de entrada y salida por calendario.
    entry_price_raw = prev_close.where(entries)
    entry_price = entry_price_raw.ffill()

    # Máscara de "posición abierta" aproximada de forma causal: desde una
    # entrada hasta la siguiente salida de calendario (o nueva entrada).
    state = pd.Series(0, index=df.index)
    open_flag = False
    state_vals = np.zeros(len(df), dtype=bool)
    entries_arr = entries.to_numpy()
    exits_arr = exits_calendar.to_numpy()
    for i in range(len(df)):
        if entries_arr[i]:
            open_flag = True
        state_vals[i] = open_flag
        if exits_arr[i]:
            open_flag = False
    in_position = pd.Series(state_vals, index=df.index)

    stop_level = entry_price - stop_atr * atr
    stop_hit = in_position & (close < stop_level)

    exits = exits_calendar | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits