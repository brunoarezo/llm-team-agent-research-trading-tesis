import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_min": (0.05, 0.45, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}

# Horas FIJAS del cierre/apertura de la sesión de contado americana para barras
# de 1h (índice asumido en hora de mercado de EE.UU., barra etiquetada por su
# inicio). No son parámetros libres: son un hecho de calendario, no se ajustan.
_SESSION_CLOSE_HOUR = 15  # barra 15:00-16:00 -> última barra de la sesión de contado
_SESSION_OPEN_HOUR = 9    # barra 9:00-10:00  -> primera barra de la sesión siguiente


def _session_flags(df):
    hour = df.index.hour
    is_close_bar = pd.Series(hour == _SESSION_CLOSE_HOUR, index=df.index)
    is_open_bar = pd.Series(hour == _SESSION_OPEN_HOUR, index=df.index)
    return is_close_bar, is_open_bar


def _daily_context(df, atr_n):
    day = pd.Series(df.index.normalize(), index=df.index)

    # Rango de la jornada EN CURSO conocido SOLO hasta la barra actual.
    # cummax/cummin son causales: nunca incorporan barras futuras del mismo día.
    day_high_so_far = df.groupby(day)["high"].cummax()
    day_low_so_far = df.groupby(day)["low"].cummin()
    day_range_so_far = day_high_so_far - day_low_so_far

    close_position = (df["close"] - day_low_so_far) / day_range_so_far.replace(0.0, np.nan)

    # Rango diario COMPLETO por jornada. Se calcula sobre todas las barras del
    # día, pero solo se usa desplazado un día entero (ver más abajo), de modo
    # que la jornada D nunca aporta información a sí misma: el ATR asignado a
    # cualquier barra de la jornada D depende exclusivamente de jornadas < D.
    daily_high = df.groupby(day)["high"].max()
    daily_low = df.groupby(day)["low"].min()
    daily_range = daily_high - daily_low

    atr_daily = daily_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_prior_daily = atr_daily.shift(1)  # excluye la jornada actual (usa D-1 ... D-atr_n)

    atr_prior = day.map(atr_prior_daily)
    range_ratio = day_range_so_far / atr_prior.replace(0.0, np.nan)

    return day_range_so_far, close_position, atr_prior, range_ratio


def indicators(df, pos_min, range_mult, atr_n):
    is_close_bar, is_open_bar = _session_flags(df)
    day_range_so_far, close_position, atr_prior, range_ratio = _daily_context(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    out["day_range_so_far"] = day_range_so_far
    out["close_position"] = close_position
    out["atr_prior"] = atr_prior
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, pos_min, range_mult, atr_n):
    is_close_bar, is_open_bar = _session_flags(df)
    _, close_position, atr_prior, range_ratio = _daily_context(df, atr_n)

    valid = atr_prior.notna() & close_position.notna()
    within_center = (close_position >= pos_min) & (close_position <= (1.0 - pos_min))
    not_extreme_range = range_ratio < range_mult

    entries = is_close_bar & valid & within_center & not_extreme_range
    exits = is_open_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits