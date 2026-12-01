import pandas as pd
import numpy as np

PARAM_SPACE = {
    "us_start": (11, 15, "int"),
    "us_end": (19, 23, "int"),
    "lookback_days": (10, 90, "int"),
    "hold_bars": (2, 12, "int"),
    "threshold_quantile": (0.6, 0.95, "float"),
}


def _us_session_return(df, us_start, us_end):
    """
    Retorno del tramo americano (open de la barra us_start -> close de la
    barra us_end-1) del mismo dia calendario. El valor se materializa
    unicamente en la barra de hora us_end (primera barra de la sesion
    asiatica); en el resto de horas queda en NaN.

    No hay uso de informacion futura: el valor que se conserva en la barra
    us_end depende solo de barras estrictamente anteriores a ella dentro del
    mismo dia (us_start y us_end-1 < us_end).
    """
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    open_start = df["open"].where(hour == us_start)
    close_end = df["close"].where(hour == (us_end - 1) % 24)

    # Solo hay (a lo sumo) un valor no-nulo por dia en cada serie; "max"
    # ignora los NaN y difunde ese unico valor a todas las filas del dia.
    open_by_day = open_start.groupby(day).transform("max")
    close_by_day = close_end.groupby(day).transform("max")

    us_return = close_by_day / open_by_day - 1.0
    us_return = us_return.where(hour == us_end)
    return us_return


def indicators(df, us_start, us_end, lookback_days, hold_bars, threshold_quantile):
    hour = df.index.hour

    us_return = _us_session_return(df, us_start, us_end)

    # Serie compacta (solo las barras donde us_return esta definido, ~1 por
    # dia) para construir el umbral historico. El shift(1) excluye el propio
    # dia actual del calculo de su umbral: solo usa dias estrictamente
    # anteriores.
    daily_return = us_return.dropna()
    rolling_threshold = (
        daily_return.rolling(window=lookback_days, min_periods=lookback_days)
        .quantile(threshold_quantile)
        .shift(1)
    )
    threshold_hourly = rolling_threshold.reindex(df.index)

    is_first_asia_bar = hour == us_end
    asia_open = df["open"].where(is_first_asia_bar)
    asia_close = df["close"].where(is_first_asia_bar)
    asia_bullish = (df["close"] > df["open"]).where(is_first_asia_bar)

    out = pd.DataFrame(index=df.index)
    out["us_return"] = us_return
    out["us_return_threshold"] = threshold_hourly
    out["asia_open"] = asia_open
    out["asia_close"] = asia_close
    out["asia_bullish"] = asia_bullish
    return out


def generate_signals(df, us_start, us_end, lookback_days, hold_bars, threshold_quantile):
    ind = indicators(df, us_start, us_end, lookback_days, hold_bars, threshold_quantile)
    hour = df.index.hour
    is_first_asia_bar = pd.Series(hour == us_end, index=df.index)

    strong_us_close = (ind["us_return"] > 0) & (ind["us_return"] > ind["us_return_threshold"])
    asia_confirms = ind["asia_close"] > ind["asia_open"]

    entries = is_first_asia_bar & strong_us_close & asia_confirms
    entries = entries.fillna(False).astype(bool)

    # Precio minimo de la barra de entrada, mantenido (forward-fill) mientras
    # no aparezca una nueva entrada. Solo usa la propia barra de entrada y
    # barras posteriores, nunca informacion futura respecto de cada punto.
    entry_low = df["low"].where(entries).ffill()
    stop_exit = df["close"] < entry_low

    # Salida por tiempo: hold_bars barras despues de cada entrada. shift con
    # n positivo solo mira hacia atras (usa entradas ya ocurridas).
    time_exit = entries.shift(hold_bars, fill_value=False)

    exits = (stop_exit | time_exit).fillna(False).astype(bool)

    return entries, exits