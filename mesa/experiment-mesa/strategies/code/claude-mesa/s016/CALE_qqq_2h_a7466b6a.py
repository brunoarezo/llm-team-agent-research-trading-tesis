import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dow": (1, 4, "int"),
    "dmin": (0.1, 1.2, "float"),
    "hold": (2, 5, "int"),
}


def indicators(df, n_dow, dmin, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range y ATR% usando SOLO barras pasadas (shift(1) excluye la barra actual)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=40, min_periods=40).mean().shift(1)
    atr_pct = atr / close

    # Open del primer bar del dia de broker: 'first' dentro del grupo usa
    # solo la primera fila, que ya ocurrio antes (o es) de la barra actual
    # dentro del mismo dia; no usa barras futuras del dia.
    day_key = df.index.normalize()
    day_open = df.groupby(day_key)["open"].transform("first")
    ret_dia = close / day_open - 1.0

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)  # Mon=0 ... Fri=4

    # Dia elegible = esta entre los n_dow ULTIMOS dias de negociacion de la
    # semana calendario (Mon..Fri). Se calcula a partir del weekday de la
    # PROPIA barra (dato ya conocido en el momento de la barra), sin usar
    # el conteo de dias de la semana completa (eso si seria informacion
    # futura dentro de la semana).
    eligible_day = (weekday >= (5 - n_dow)).astype(int)

    out = pd.DataFrame(
        {
            "ret_dia": ret_dia,
            "atr_pct": atr_pct,
            "day_open": day_open,
            "hour": hour,
            "weekday": weekday,
            "eligible_day": eligible_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_dow, dmin, hold):
    ind = indicators(df, n_dow, dmin, hold)

    hour = ind["hour"]
    is_last_bar = hour == 22   # open de esta barra = 15:00 NY, sesion regular
    is_penult_bar = hour == 20  # close de esta barra = ret_dia de referencia

    eligible_day = ind["eligible_day"].astype(bool)

    # ret_dia y atr_pct se miden en la barra PENULTIMA (hour==20) del mismo
    # dia; al estar esa barra inmediatamente antes de la de entrada
    # (hour==22), shift(1) trae ese valor a la fila de entrada sin usar
    # ninguna informacion posterior a la barra de entrada.
    ret_dia_ref = ind["ret_dia"].shift(1)
    atr_pct_ref = ind["atr_pct"].shift(1)

    weak_condition = ret_dia_ref <= (-dmin * atr_pct_ref)

    entries = is_last_bar & eligible_day & weak_condition & (hour != 0)
    entries = entries.fillna(False).astype(bool)

    # Salida al close de la barra 'hold' posiciones despues de la entrada
    # (2a o 3a barra del dia de broker siguiente, 11:00/13:00 NY). Esto es
    # una proyeccion mecanica hacia adelante de una entrada ya ocurrida
    # (shift positivo), no una lectura de datos futuros para decidir la
    # entrada en si.
    exits = entries.shift(hold)
    exits = exits.fillna(False).astype(bool)

    return entries, exits