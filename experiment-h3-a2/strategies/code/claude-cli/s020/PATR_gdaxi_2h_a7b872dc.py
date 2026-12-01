import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_entrada": (0, 4, "int"),
    "n_barra_entrada": (0, 6, "int"),
    "hold_bars": (1, 10, "int"),
    "n_media": (5, 30, "int"),
}


def _bar_context(df):
    date_idx = df.index.normalize()

    dayofweek = pd.Series(df.index.dayofweek, index=df.index, dtype=float)

    bar_position = df.groupby(date_idx).cumcount()
    bar_position = pd.Series(bar_position.values, index=df.index, dtype=float)

    daily_close = df["close"].groupby(date_idx).last()
    daily_return = daily_close.pct_change()
    prev_day_return_by_date = daily_return.shift(1)
    prev_day_return = pd.Series(
        date_idx.map(prev_day_return_by_date), index=df.index, dtype=float
    )

    return dayofweek, bar_position, prev_day_return


def indicators(df, d_entrada, n_barra_entrada, hold_bars, n_media):
    close = df["close"]
    dayofweek, bar_position, prev_day_return = _bar_context(df)
    sma = close.rolling(window=n_media, min_periods=n_media).mean()

    dia_dist = dayofweek - float(d_entrada)
    barra_dist = bar_position - float(n_barra_entrada)

    out = pd.DataFrame(
        {
            "dayofweek": dayofweek,
            "bar_position": bar_position,
            "prev_day_return": prev_day_return,
            "sma": sma,
            "dia_dist": dia_dist,
            "barra_dist": barra_dist,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_entrada, n_barra_entrada, hold_bars, n_media):
    close = df["close"]
    dayofweek, bar_position, prev_day_return = _bar_context(df)
    sma = close.rolling(window=n_media, min_periods=n_media).mean()

    es_dia_objetivo = dayofweek == float(d_entrada)
    es_barra_objetivo = bar_position == float(n_barra_entrada)
    dia_anterior_negativo = (prev_day_return < 0).fillna(False)

    entries = (es_dia_objetivo & es_barra_objetivo & dia_anterior_negativo).fillna(False)

    hold_exit = entries.shift(hold_bars).fillna(False).astype(bool)
    sma_exit = (close > sma).fillna(False)

    exits = (hold_exit | sma_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)