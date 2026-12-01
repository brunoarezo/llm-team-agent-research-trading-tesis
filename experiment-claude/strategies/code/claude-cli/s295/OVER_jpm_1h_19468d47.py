import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "min_ret_ultima": (-0.01, 0.01, "float"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "close_hour": (13, 20, "int"),
}


def indicators(df, min_ret_ultima, atr_n, atr_mult, close_hour):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango verdadero (true range) de cada barra, usando el cierre anterior.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR medio de las `atr_n` barras PREVIAS a la barra actual (excluye la actual).
    atr_avg = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    # Mediana de largo plazo del propio ATR medio, calculada solo con el pasado
    # (expanding, causal: nunca usa barras futuras).
    atr_long_median = atr_avg.expanding(min_periods=max(atr_n * 3, 30)).median()

    # Retorno de la barra que se acaba de cerrar (open->close de esa misma barra).
    ret_last = (close - open_) / open_.replace(0, np.nan)

    # Identificación de la barra de apertura de cada día: usa únicamente la
    # fecha de la barra actual comparada con la de la barra ANTERIOR (shift
    # hacia atrás), lo cual nunca consulta información futura.
    bar_date = pd.Series(df.index.normalize(), index=df.index)
    first_of_day = bar_date.ne(bar_date.shift(1))

    # Identificación de la barra de cierre de sesión: se basa exclusivamente
    # en la hora de la propia marca temporal de la barra actual (dato
    # estructural conocido de antemano, no un valor de precio futuro), por lo
    # que no constituye uso de información posterior a la barra actual.
    bar_hour = pd.Series(df.index.hour, index=df.index)
    last_of_day = bar_hour.eq(close_hour)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg_prev"] = atr_avg
    out["atr_long_median"] = atr_long_median
    out["ret_last_bar"] = ret_last
    out["bar_hour"] = bar_hour
    out["first_of_day"] = first_of_day
    out["last_of_day"] = last_of_day
    return out


def generate_signals(df, min_ret_ultima, atr_n, atr_mult, close_hour):
    ind = indicators(df, min_ret_ultima, atr_n, atr_mult, close_hour)

    vol_ok = (ind["atr_avg_prev"] <= atr_mult * ind["atr_long_median"]).fillna(False)
    ret_ok = (ind["ret_last_bar"] >= min_ret_ultima).fillna(False)
    last_of_day = ind["last_of_day"].fillna(False)
    first_of_day = ind["first_of_day"].fillna(False)

    entries = (last_of_day & ret_ok & vol_ok).fillna(False)
    exits = first_of_day.fillna(False)

    return entries, exits