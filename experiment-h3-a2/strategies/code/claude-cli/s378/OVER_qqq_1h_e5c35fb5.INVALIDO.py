import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "caida_min": (0.0, 2.0, "float"),
}


def _session_building_blocks(df):
    """Bloques intermedios reutilizados por indicators() y generate_signals()."""
    dates = df.index.normalize()

    # Primera barra de cada sesión: cambia la fecha respecto a la barra anterior.
    # Usa shift(1) (pasado), nunca información futura.
    dates_series = pd.Series(dates, index=df.index)
    prev_dates = dates_series.shift(1)
    is_first_bar = (dates_series != prev_dates).astype(bool)

    # Última barra de la sesión regular de EE. UU. (9:30-16:00 ET): la barra
    # cuya hora cae en el último tramo horario antes del cierre.
    is_last_bar = (df.index.hour == 15).astype(bool) if hasattr(df.index, "hour") else pd.Series(False, index=df.index)
    is_last_bar = pd.Series(is_last_bar, index=df.index)

    # Open del primer registro de cada sesión, propagado dentro del día (solo
    # usa el propio primer valor del grupo, ya conocido desde que ocurre).
    day_open = df.groupby(dates)["open"].transform("first")

    # Retorno de la sesión en curso, barra a barra, sin mirar el cierre final.
    intraday_return = (df["close"] - day_open) / day_open

    return dates, is_first_bar, is_last_bar, day_open, intraday_return


def _atr_per_bar(df, dates, atr_len):
    """ATR diario calculado con días PREVIOS (shift(1) hacia el pasado)."""
    daily = df.groupby(dates).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_len, min_periods=atr_len).mean()
    # Desplazamos un día hacia adelante: el ATR disponible al abrir la sesión
    # de hoy solo usa rangos de días estrictamente anteriores.
    atr_daily_known = atr_daily.shift(1)

    dates_series = pd.Series(dates, index=df.index)
    atr_bar = dates_series.map(atr_daily_known)
    return atr_bar


def indicators(df, atr_len, caida_min):
    dates, is_first_bar, is_last_bar, day_open, intraday_return = _session_building_blocks(df)
    atr_bar = _atr_per_bar(df, dates, atr_len)

    drop = day_open - df["close"]
    threshold = caida_min * atr_bar

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["intraday_return"] = intraday_return
    out["atr_bar"] = atr_bar
    out["drop"] = drop
    out["threshold"] = threshold
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, atr_len, caida_min):
    dates, is_first_bar, is_last_bar, day_open, intraday_return = _session_building_blocks(df)
    atr_bar = _atr_per_bar(df, dates, atr_len)

    drop = day_open - df["close"]
    threshold = caida_min * atr_bar

    session_negative = intraday_return < 0
    enough_drop = drop >= threshold  # con caida_min=0 esto es siempre cierto
    enough_drop = enough_drop.fillna(False)

    entries = (is_last_bar & session_negative & enough_drop).fillna(False)

    # Salida incondicional: cierre de la primera barra de la siguiente sesión.
    exits = is_first_bar.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits