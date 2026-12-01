import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "retroceso_n": (2, 10, "int"),
    "range_mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (2, 10, "int"),
}

_SESSION_CLOSE_HOUR = 21  # cierre de contado EE.UU. en UTC, barras de 1h


def indicators(df, retroceso_n, range_mult, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    date_key = df.index.normalize()

    # posicion de cada barra dentro de su sesion (0 = apertura de esa sesion)
    bar_in_day = close.groupby(date_key).cumcount()

    # rango acumulado de la sesion en curso usando solo barras ya cerradas
    day_high_cum = high.groupby(date_key).cummax()
    day_low_cum = low.groupby(date_key).cummin()
    day_range = day_high_cum - day_low_cum

    # ATR diario calculado con velas DIARIAS ya cerradas, desplazado 1 dia
    # para no usar nunca el rango de la sesion todavia en curso
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    atr_mapped = atr_daily.reindex(date_key)
    atr_mapped.index = df.index
    atr_mapped = atr_mapped.ffill()

    # retorno de las ultimas N barras completas de la MISMA sesion
    close_n_ago = close.shift(retroceso_n)
    retroceso_pct = close / close_n_ago - 1.0
    enough_bars_in_session = bar_in_day >= retroceso_n
    retroceso_pct = retroceso_pct.where(enough_bars_in_session)

    is_close_bar = pd.Series((df.index.hour == _SESSION_CLOSE_HOUR).astype(float), index=df.index)
    is_open_bar = (bar_in_day == 0).astype(float)

    range_threshold = range_mult * atr_mapped

    out = pd.DataFrame(
        {
            "retroceso_pct": retroceso_pct,
            "day_range": day_range,
            "atr_daily_mapped": atr_mapped,
            "range_threshold": range_threshold,
            "bar_in_day": bar_in_day.astype(float),
            "is_close_bar": is_close_bar,
            "is_open_bar": is_open_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, retroceso_n, range_mult, atr_n, hold_max):
    ind = indicators(df, retroceso_n, range_mult, atr_n, hold_max)

    condicion_cierre = ind["is_close_bar"] > 0.5
    condicion_caida = ind["retroceso_pct"] < 0
    condicion_rango = ind["day_range"] <= ind["range_threshold"]

    entries_raw = (
        condicion_cierre
        & condicion_caida.fillna(False)
        & condicion_rango.fillna(False)
    ).fillna(False)

    is_open_bar = (ind["is_open_bar"] > 0.5).fillna(False)

    n = len(df)
    entries_raw_vals = entries_raw.to_numpy()
    is_open_vals = is_open_bar.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if is_open_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits