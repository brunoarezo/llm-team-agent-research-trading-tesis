import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_entry": (8, 18, "int"),
    "thr_atr": (0.1, 1.5, "float"),
    "h_exit": (14, 22, "int"),
}


def _session_first_close(df):
    """Cierre de la primera barra de cada día (solo usa info ya conocida
    dentro del mismo día, calculado barra a barra sin mirar al futuro)."""
    dates = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index.date, index=df.index)
    first_close = df.groupby(dates)["close"].transform("first")
    return first_close, dates


def indicators(df, h_entry, thr_atr, h_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=24, min_periods=24).mean()

    first_close, dates = _session_first_close(df)

    # Caída acumulada desde la primera barra de la sesión europea hasta
    # la barra actual, en unidades de ATR(24). Solo usa datos de la
    # propia sesión hasta la barra presente (nada posterior).
    price_drop = first_close - close
    drop_in_atr = price_drop / atr.replace(0, np.nan)

    hours = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr24": atr,
            "session_first_close": first_close,
            "price_drop": price_drop,
            "drop_in_atr": drop_in_atr,
            "hour": hours,
        },
        index=df.index,
    )
    out["_date"] = dates
    return out


def generate_signals(df, h_entry, thr_atr, h_exit):
    ind = indicators(df, h_entry, thr_atr, h_exit)

    hour = ind["hour"]
    dates = ind["_date"]
    drop_in_atr = ind["drop_in_atr"]

    weak_morning = drop_in_atr >= thr_atr

    entries = (hour == h_entry) & weak_morning & drop_in_atr.notna()

    # Salida: a la hora h_exit del mismo día; si esa hora no existe ese
    # día, en la última barra disponible de ese día (información
    # estructural del índice, no de precios futuros).
    has_hexit = hour.groupby(dates).transform(lambda s: (s == h_exit).any())

    last_idx_per_day = df.groupby(dates).apply(lambda g: g.index[-1])
    is_last_bar_of_day = pd.Series(False, index=df.index)
    is_last_bar_of_day.loc[last_idx_per_day.values] = True

    exits = (hour == h_exit) | ((~has_hexit) & is_last_bar_of_day)
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits