import pandas as pd

PARAM_SPACE = {
    "d_entrada": (0, 4, "int"),
    "mom_n": (3, 30, "int"),
    "hold_bars": (2, 24, "int"),
    "stop_n": (3, 30, "int"),
}


def indicators(df, d_entrada, mom_n, hold_bars, stop_n):
    # Momentum acumulado de las últimas mom_n barras cerradas (causal).
    momentum = df["close"].pct_change(mom_n)

    # Nivel de stop: mínimo de las últimas stop_n barras, excluyendo la barra
    # actual (shift(1) hacia adelante en el tiempo, nunca hacia atrás).
    stop_level = df["low"].rolling(stop_n).min().shift(1)

    # Metadatos de calendario de cada barra (propiedad de la propia barra,
    # conocida en el momento de su cierre, no derivada de precios futuros).
    weekday = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "momentum": momentum,
            "stop_level": stop_level,
            "weekday": weekday,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_entrada, mom_n, hold_bars, stop_n):
    ind = indicators(df, d_entrada, mom_n, hold_bars, stop_n)

    # "Última barra del día": la hora máxima que aparece en la rejilla horaria
    # del propio índice (constante de calendario, no un dato de precio ni una
    # comparación barra-a-barra con el futuro).
    last_hour = int(df.index.hour.max())
    is_last_bar_of_day = df.index.hour == last_hour

    weekday_match = ind["weekday"] == float(d_entrada)
    momentum_ok = ind["momentum"] > 0

    entries = weekday_match & is_last_bar_of_day & momentum_ok
    entries = entries.fillna(False).astype(bool)

    # Salida por holding fijo: hold_bars barras después de cada entrada.
    hold_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada por stop: cierre por debajo del mínimo de las
    # últimas stop_n barras (ya calculado de forma causal en indicators).
    stop_exit = (df["close"] < ind["stop_level"]) & ind["stop_level"].notna()

    exits = (hold_exit | stop_exit).astype(bool)

    return entries, exits