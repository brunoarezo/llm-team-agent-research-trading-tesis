import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (13, 17, "int"),
    "open_hour": (7, 10, "int"),
    "atr_period": (10, 30, "int"),
    "atr_mult": (1.0, 2.5, "float"),
    "min_ret": (0.0, 0.5, "float"),
}


def _session_open_price(df, open_hour):
    day = df.index.normalize()
    is_open_bar = df.index.hour == open_hour
    open_price = pd.Series(np.where(is_open_bar, df["open"], np.nan), index=df.index)
    open_price = pd.Series(open_price.values, index=day).groupby(level=0).ffill()
    open_price.index = df.index
    return open_price.ffill()


def indicators(df, close_hour, open_hour, atr_period, atr_mult, min_ret):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    session_open = _session_open_price(df, open_hour)

    session_ret = (close - session_open) / session_open
    bar_ret = (close - open_) / open_

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["session_ret"] = session_ret
    out["bar_ret"] = bar_ret
    out["atr"] = atr
    out["is_close_bar"] = (df.index.hour == close_hour).astype(int)
    out["is_open_bar"] = (df.index.hour == open_hour).astype(int)
    return out


def generate_signals(df, close_hour, open_hour, atr_period, atr_mult, min_ret):
    ind = indicators(df, close_hour, open_hour, atr_period, atr_mult, min_ret)

    is_weekday = df.index.dayofweek < 5
    is_close_bar = ind["is_close_bar"].astype(bool)
    is_open_bar = ind["is_open_bar"].astype(bool)

    session_weak = ind["session_ret"] < -min_ret / 100.0
    bar_weak = ind["bar_ret"] < -min_ret / 100.0

    entries = is_weekday & is_close_bar & session_weak & bar_weak
    entries = entries & ind["atr"].notna()
    entries = entries.fillna(False)

    # Salida programada: barra de apertura europea del día siguiente
    scheduled_exit = is_weekday & is_open_bar

    # Stop de protección: 1.5*ATR por debajo del precio de entrada,
    # calculado de forma causal siguiendo la posición abierta más reciente.
    entry_price = pd.Series(np.where(entries, df["close"], np.nan), index=df.index).ffill()
    entry_atr = pd.Series(np.where(entries, ind["atr"], np.nan), index=df.index).ffill()
    stop_level = entry_price - atr_mult * entry_atr
    stop_hit = df["close"] < stop_level

    exits = (scheduled_exit | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits