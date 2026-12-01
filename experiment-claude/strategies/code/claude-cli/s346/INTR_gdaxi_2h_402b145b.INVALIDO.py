import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 60, "int"),
    "bars_per_day": (3, 10, "int"),
}


def _day_id(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, trend_len, bars_per_day):
    close = df["close"]
    open_ = df["open"]

    day_id = _day_id(df)

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    day_open = open_.groupby(day_id).transform("first")
    intraday_move = close - day_open

    bar_in_day = day_id.groupby(day_id).cumcount()
    day_size = day_id.groupby(day_id).transform("size")
    bars_remaining = day_size - bar_in_day - 1

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["day_open"] = day_open
    out["intraday_move"] = intraday_move
    out["bars_remaining"] = bars_remaining
    out["day_size"] = day_size
    return out


def generate_signals(df, trend_len, bars_per_day):
    close = df["close"]
    ind = indicators(df, trend_len, bars_per_day)

    day_id = _day_id(df)
    day_size = ind["day_size"]
    bars_remaining = ind["bars_remaining"]

    # Barra de entrada: la penúltima barra disponible del día (se entra a su
    # cierre y se mantiene hasta el cierre de la última barra del día).
    # Si el día tiene menos barras que bars_per_day no se fuerza nada extra:
    # simplemente se usa la estructura real del día (bars_remaining == 1).
    is_entry_bar = bars_remaining == 1

    uptrend_regime = close > ind["sma_trend"]
    day_up = close > ind["day_open"]

    entries = is_entry_bar & day_up & uptrend_regime
    entries = entries.fillna(False)

    # Salidas: cierre obligatorio en la última barra del día (bars_remaining == 0)
    is_last_bar = bars_remaining == 0

    # Protección: el cierre cae por debajo del open del día (se invalida la
    # dirección del día) en una barra intermedia cualquiera.
    invalidated = close < ind["day_open"]

    exits = (is_last_bar | invalidated).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits