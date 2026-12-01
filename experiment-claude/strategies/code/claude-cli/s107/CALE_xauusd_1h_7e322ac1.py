import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "umbral_impulso": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
}


def _daily_context(df, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    daily_close = close.resample("1D").last().dropna()
    daily_high = high.resample("1D").max().dropna()
    daily_low = low.resample("1D").min().dropna()

    prev_daily_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    daily_return = daily_close.diff()

    # Se desplaza un día: el valor "de hoy" refleja el día anterior (martes),
    # y ya está completamente cerrado y disponible al abrir la sesión del día siguiente (miércoles).
    martes_return = daily_return.shift(1)
    martes_atr = daily_atr.shift(1)

    return martes_return, martes_atr


def indicators(df, hora_entrada, umbral_impulso, atr_n, hold_bars):
    martes_return, martes_atr = _daily_context(df, atr_n)

    day_key = df.index.normalize()
    martes_return_h = pd.Series(
        martes_return.reindex(day_key).to_numpy(), index=df.index
    )
    martes_atr_h = pd.Series(
        martes_atr.reindex(day_key).to_numpy(), index=df.index
    )

    ratio = martes_return_h.abs() / martes_atr_h

    out = pd.DataFrame(
        {
            "martes_return": martes_return_h,
            "atr_ref": martes_atr_h,
            "impulso_ratio": ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, umbral_impulso, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, umbral_impulso, atr_n, hold_bars)

    is_wednesday = df.index.dayofweek == 2
    is_entry_hour = df.index.hour == hora_entrada
    valid = ind["martes_return"].notna() & ind["atr_ref"].notna() & (ind["atr_ref"] > 0)
    sin_impulso = ind["martes_return"].abs() < (umbral_impulso * ind["atr_ref"])

    entries = pd.Series(
        is_wednesday & is_entry_hour & valid.to_numpy() & sin_impulso.to_numpy(),
        index=df.index,
    ).fillna(False)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries.astype(bool), exits