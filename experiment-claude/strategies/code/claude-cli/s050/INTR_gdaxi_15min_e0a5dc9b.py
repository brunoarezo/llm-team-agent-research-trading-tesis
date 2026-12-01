import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 100, "int"),
    "gap_k": (0.5, 3.0, "float"),
    "close_frac": (0.0, 0.9, "float"),
    "hold_bars": (2, 30, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def indicators(df, atr_period, gap_k, close_frac, hold_bars, stop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Calendario de sesiones (una etiqueta por dia calendario, causal)
    day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = day.ne(day.shift(1))

    # Cierre de la sesion anterior: se calcula con el ultimo close de cada
    # dia y se desplaza un dia -> en la primera barra del dia D solo usamos
    # informacion completa del dia D-1, nunca del propio dia D.
    daily_close_by_day = close.groupby(day).last()
    prev_day_close_by_day = daily_close_by_day.shift(1)
    prev_close = day.map(prev_day_close_by_day)

    # ATR clasico sobre barras de 15min, desplazado una barra para no usar
    # el rango de la barra actual en su propia normalizacion.
    prev_bar_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_bar_close).abs(),
            (low - prev_bar_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prior = atr.shift(1)

    # Gap de apertura normalizado por ATR (en unidades de ATR)
    gap = open_ - prev_close
    gn = gap / atr_prior

    # Fuerza de la primera barra: donde cierra dentro de su propio rango
    bar_range = (high - low).replace(0, np.nan)
    strength = (close - low) / bar_range

    # Posicion (en barras) dentro de la sesion, causal (cumcount)
    bar_idx_in_day = df.groupby(day).cumcount()

    # Minimo y ATR de la barra de entrada, propagados hacia adelante
    # SOLO dentro del mismo dia (ffill causal: usa el propio inicio del dia)
    entry_low = low.where(is_first_bar).groupby(day).ffill()
    entry_atr = atr_prior.where(is_first_bar).groupby(day).ffill()

    out = pd.DataFrame(
        {
            "prev_close": prev_close,
            "atr_prior": atr_prior,
            "gap": gap,
            "gn": gn,
            "strength": strength,
            "bar_idx_in_day": bar_idx_in_day.astype(float),
            "entry_low": entry_low,
            "entry_atr": entry_atr,
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, gap_k, close_frac, hold_bars, stop_k):
    ind = indicators(df, atr_period, gap_k, close_frac, hold_bars, stop_k)
    close = df["close"]
    low = df["low"]

    entries = (
        (ind["is_first_bar"] > 0.5)
        & (ind["gn"] < -gap_k)
        & (ind["strength"] > close_frac)
        & ind["atr_prior"].notna()
        & (ind["atr_prior"] > 0)
    ).fillna(False)

    gap_closed = close >= ind["prev_close"]
    time_exit = ind["bar_idx_in_day"] >= hold_bars
    stop_hit = low <= (ind["entry_low"] - stop_k * ind["entry_atr"])

    exits = (
        (ind["bar_idx_in_day"] > 0) & (gap_closed | time_exit | stop_hit)
    ).fillna(False)

    return entries.astype(bool), exits.astype(bool)