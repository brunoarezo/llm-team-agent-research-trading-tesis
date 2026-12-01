import numpy as np
import pandas as pd

# Estrategia: "Compra del pánico de apertura" en el Nasdaq (NDX, 15min)
#
# Se define el rango de apertura (OR) con las primeras n_apertura barras de
# cada sesión. Una vez cerrado ese rango (es decir, a partir de la barra
# n_apertura, nunca antes), se compra cuando una barra posterior:
#   (a) perfora el mínimo del OR en más de frac_ext veces la amplitud del OR,
#   (b) cierra de nuevo por encima del mínimo del OR (la ruptura no se sostuvo),
#   (c) lo hace con volumen que NO supera mult_vol veces el volumen medio de
#       las barras de apertura (ruptura sin participación real).
#
# Se sale por objetivo (vuelta al máximo del OR), por stop (stop_frac veces
# la amplitud del OR por debajo del precio de entrada) o al cierre de la
# sesión, lo que ocurra antes. Todos los cálculos del rango de apertura se
# fijan usando exclusivamente las n_apertura primeras barras de cada día y
# solo se exponen/usan a partir de la barra siguiente a que ese rango quede
# cerrado, por lo que ninguna barra usa información de barras futuras.

PARAM_SPACE = {
    "n_apertura": (2, 8, "int"),      # nº de barras de 15min que forman el rango de apertura
    "frac_ext": (0.1, 1.5, "float"),  # perforación mínima del OR-low, en múltiplos de la amplitud del OR
    "mult_vol": (0.5, 3.0, "float"),  # techo de volumen de la barra de ruptura, en múltiplos del vol. medio de apertura
    "stop_frac": (0.2, 2.0, "float"), # stop, en múltiplos de la amplitud del OR, por debajo del precio de entrada
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def _bar_num(df, date):
    # Nº de barra dentro de la sesión (0 = primera barra del día). Causal:
    # solo cuenta barras ya vistas en el orden cronológico del DataFrame.
    return df.groupby(date).cumcount()


def indicators(df, n_apertura, frac_ext, mult_vol, stop_frac):
    date = _session_date(df)
    bar_num = _bar_num(df, date)
    is_opening = bar_num < n_apertura
    valid = ~is_opening  # solo a partir de que el rango de apertura ya cerró

    # Los máximos/mínimos/volumen medio del rango de apertura se calculan
    # EXCLUSIVAMENTE con las barras de apertura (bar_num < n_apertura) de
    # cada día. Esas barras, a su vez, quedan enmascaradas (NaN) para el
    # resultado final: el valor del OR solo se "publica" desde la primera
    # barra posterior al cierre del rango, momento en el que ya es un dato
    # enteramente pasado respecto a cualquier barra donde se use.
    opening_high = df["high"].where(is_opening)
    opening_low = df["low"].where(is_opening)
    opening_vol = df["volume"].where(is_opening)

    or_high_raw = opening_high.groupby(date).transform("max")
    or_low_raw = opening_low.groupby(date).transform("min")
    or_avg_vol_raw = opening_vol.groupby(date).transform("mean")

    or_high = or_high_raw.where(valid)
    or_low = or_low_raw.where(valid)
    or_avg_vol = or_avg_vol_raw.where(valid)
    or_range = (or_high - or_low).where(valid)

    # Extensión de la barra actual por debajo del OR-low, normalizada por la
    # amplitud del OR (solo usa el low de la barra actual, dato disponible
    # en el momento de evaluar esa misma barra).
    ext_frac = (or_low - df["low"]) / or_range
    ext_frac = ext_frac.where(valid)

    # Volumen de la barra actual respecto al volumen medio de apertura.
    vol_ratio = df["volume"] / or_avg_vol
    vol_ratio = vol_ratio.where(valid)

    out = pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "or_range": or_range,
            "or_avg_vol": or_avg_vol,
            "ext_frac": ext_frac,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_apertura, frac_ext, mult_vol, stop_frac):
    date = _session_date(df)
    bar_num = _bar_num(df, date)
    valid = bar_num >= n_apertura

    ind = indicators(df, n_apertura, frac_ext, mult_vol, stop_frac)

    # (a) perforación del OR-low en más de frac_ext veces la amplitud del OR
    breach = ind["ext_frac"] > frac_ext
    # (b) el cierre recupera el OR-low: la ruptura no se sostuvo
    reclaim = df["close"] > ind["or_low"]
    # (c) sin participación: volumen de la barra <= mult_vol * vol medio de apertura
    low_participation = df["volume"] <= (mult_vol * ind["or_avg_vol"])

    entries = (valid & breach & reclaim & low_participation).fillna(False)

    # Precio de entrada de la operación abierta ese día, propagado hacia
    # adelante SOLO dentro de la misma sesión (ffill causal, nunca cruza a
    # otro día ni usa barras futuras).
    entry_price_raw = df["close"].where(entries)
    entry_price = entry_price_raw.groupby(date).ffill()
    has_position = entry_price.notna()

    # Salida por objetivo: el precio vuelve a tocar el máximo del rango de apertura
    take_profit = (df["high"] >= ind["or_high"]).fillna(False)

    # Salida por stop: cierre por debajo de entrada - stop_frac * amplitud del OR
    stop_level = entry_price - stop_frac * ind["or_range"]
    stop_loss = (df["close"] < stop_level).fillna(False)

    # Salida por cierre de sesión (barra final de la sesión de contado,
    # detectada por su propia marca de tiempo, nunca por barras futuras)
    bar_time = pd.Series(df.index.time, index=df.index)
    end_of_day = bar_time >= pd.Timestamp("15:45").time()

    exits = ((take_profit | stop_loss | end_of_day) & has_position).fillna(False)

    return entries, exits