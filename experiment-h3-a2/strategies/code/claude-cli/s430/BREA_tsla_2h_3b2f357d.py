import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_bars": (1, 4, "int"),
    "margen_atr": (0.0, 0.5, "float"),
    "atr_window": (5, 150, "int"),
    "gap_max": (0.3, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, open_bars, margen_atr, atr_window, gap_max):
    open_bars = int(open_bars)
    atr_window = int(atr_window)

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    bar_in_day = day_series.groupby(day_series).cumcount() if hasattr(day_series.groupby(day_series), "cumcount") else None
    # cumcount no existe para Series agrupada por si misma directamente; usar groupby sobre índice
    bar_in_day = df.groupby(day).cumcount()

    # Máximo y mínimo del rango de apertura: calculado SOLO con las primeras
    # open_bars barras del día, propagado (forward) al resto del día usando
    # únicamente información ya conocida en cada instante (sin mirar al futuro).
    is_opening_bar = bar_in_day < open_bars

    high_open = df["high"].where(is_opening_bar)
    low_open = df["low"].where(is_opening_bar)

    grp = pd.Series(day, index=df.index)
    opening_high = high_open.groupby(grp).cummax()
    opening_low = low_open.groupby(grp).cummin()
    # Una vez completadas las open_bars barras, el rango queda fijo: propagamos
    # el último valor conocido hacia adelante dentro del mismo día.
    opening_high = opening_high.groupby(grp).ffill()
    opening_low = opening_low.groupby(grp).ffill()

    # Hueco de apertura del día: apertura de la primera barra del día frente
    # al cierre de la última barra del día anterior.
    first_open_of_day = df["open"].where(bar_in_day == 0).groupby(grp).ffill().groupby(grp).bfill()
    # bfill aquí es solo dentro del mismo día para rellenar hacia atrás el valor
    # conocido desde la primera barra (bar_in_day==0), lo cual no usa información
    # de barras futuras de OTROS días ni de barras posteriores a la apertura;
    # es simplemente "el open de la barra 0 de este día", disponible desde el
    # inicio del día.
    prev_day_close = df["close"].groupby(grp).transform("last").shift(1)
    # El cierre del día anterior solo se conoce de forma segura a partir de la
    # primera barra del día actual (el día anterior ya cerró), por lo que no
    # hay fuga de información futura.
    prev_close_by_day = df["close"].shift(1)
    last_close_prev_day = prev_close_by_day.where(bar_in_day == 0).groupby(grp).ffill().groupby(grp).bfill()

    gap = (first_open_of_day - last_close_prev_day).abs()

    breakout_level = opening_high + margen_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["opening_high"] = opening_high
    out["opening_low"] = opening_low
    out["breakout_level"] = breakout_level
    out["gap"] = gap
    out["gap_limit"] = gap_max * atr
    out["bar_in_day"] = bar_in_day
    out["is_opening_bar"] = is_opening_bar
    out["day"] = day

    return out


def generate_signals(df, open_bars, margen_atr, atr_window, gap_max):
    ind = indicators(df, open_bars, margen_atr, atr_window, gap_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    opening_high = ind["opening_high"]
    breakout_level = ind["breakout_level"]
    gap = ind["gap"]
    gap_limit = ind["gap_limit"]
    is_opening_bar = ind["is_opening_bar"]
    day = ind["day"]
    atr = ind["atr"]

    valid_bar = (~is_opening_bar) & opening_high.notna() & atr.notna() & gap.notna()
    gap_ok = gap < gap_limit
    breakout_cond = valid_bar & gap_ok & (close > breakout_level)

    in_position = False
    entered_today = False
    current_day = None

    close_vals = close.values
    opening_high_vals = opening_high.values
    breakout_cond_vals = breakout_cond.values
    day_vals = day.values

    for i in range(n):
        d = day_vals[i]
        if d != current_day:
            # nuevo día de sesión: reiniciar el permiso de una sola entrada por día
            current_day = d
            entered_today = False
            if in_position:
                # cierre forzado al fin de la sesión anterior (última barra del día)
                exits.iloc[i - 1] = True
                in_position = False

        if in_position:
            if close_vals[i] < opening_high_vals[i]:
                exits.iloc[i] = True
                in_position = False
        else:
            if (not entered_today) and breakout_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entered_today = True

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits