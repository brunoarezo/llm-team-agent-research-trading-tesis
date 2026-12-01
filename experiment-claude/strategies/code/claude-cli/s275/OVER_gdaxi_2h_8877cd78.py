import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.0, 2.5, "float"),
    "session_end_hour": (10, 22, "int"),
    "session_start_hour": (0, 12, "int"),
}


def indicators(df, atr_n, range_mult, session_end_hour, session_start_hour):
    """
    Valores continuos intermedios:
      - day_range: rango intradía acumulado del día en curso (cummax-cummin,
        causal, no usa barras futuras del propio día).
      - atr_daily_prev: ATR diario (media móvil del True Range diario sobre
        atr_n días) calculado SOLO con días ya cerrados (desplazado 1 día),
        propagado a cada barra intradía de ese día.
      - range_ratio: day_range / atr_daily_prev.
      - is_session_end_bar / is_session_start_bar: marcadores (0/1) de si la
        barra es la de cierre/apertura de sesión según la hora del índice.
    """
    day = df.index.normalize()

    # Rango intradía acumulado dentro del propio día (causal: cummax/cummin
    # solo usa barras ya vistas dentro del día).
    day_high = df.groupby(day)["high"].cummax()
    day_low = df.groupby(day)["low"].cummin()
    day_range = day_high - day_low

    # OHLC diario agregado, usado únicamente para construir el ATR diario.
    daily = df.groupby(day).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)  # cierre del día anterior (pasado)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Se desplaza 1 día: en cualquier barra del día D solo se usa información
    # de ATR conocida hasta el cierre del día D-1 (sin mirar el propio día D).
    atr_daily_prev = atr_daily.shift(1)

    atr_on_bars = pd.Series(day, index=df.index).map(atr_daily_prev)

    range_ratio = day_range / atr_on_bars

    hour = df.index.hour
    is_session_end_bar = (hour == session_end_hour).astype(float)
    is_session_start_bar = (hour == session_start_hour).astype(float)

    out = pd.DataFrame(
        {
            "day_range": day_range,
            "atr_daily_prev": atr_on_bars,
            "range_ratio": range_ratio,
            "is_session_end_bar": is_session_end_bar,
            "is_session_start_bar": is_session_start_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, session_end_hour, session_start_hour):
    ind = indicators(df, atr_n, range_mult, session_end_hour, session_start_hour)

    is_end_bar = ind["is_session_end_bar"] >= 0.5
    is_start_bar = ind["is_session_start_bar"] >= 0.5
    range_ratio = ind["range_ratio"]

    valid_ratio = range_ratio.notna() & np.isfinite(range_ratio.astype(float))

    # Entrada: barra de cierre de la sesión europea con rango del día
    # anormalmente ancho respecto al ATR diario de días ya cerrados.
    entries = is_end_bar & valid_ratio & (range_ratio >= range_mult)

    # Salida: cierre de la primera barra de la sesión siguiente, siempre.
    exits = is_start_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits