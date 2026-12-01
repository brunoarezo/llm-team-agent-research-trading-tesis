import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_debilidad": (-2.0, 1.0, "float"),
    "filtro_tendencia": (30, 250, "int"),
    "hold_bars": (1, 5, "int"),
    "objetivo_atr": (0.25, 3.0, "float"),
}

# Hora fija (no optimizable) que aproxima el último tramo de la sesión europea.
# No depende de barras futuras: se evalúa únicamente sobre el timestamp propio
# de la barra actual (información disponible en el momento en que la barra cierra).
_LATE_SESSION_HOUR = 14
_VOL_WINDOW = 20
_ATR_WINDOW = 14


def _compute(df, umbral_debilidad, filtro_tendencia, hold_bars, objetivo_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_friday = weekday == 4
    is_monday = weekday == 0

    # Apertura de la sesión del día: el primer valor del grupo (día calendario)
    # es siempre una barra anterior o igual a la barra actual -> no usa futuro.
    day_key = idx.normalize()
    session_open = open_.groupby(day_key).transform("first")
    session_return = close / session_open - 1.0

    # Volatilidad de 20 barras (rolling, solo pasado) para normalizar el retorno de sesión.
    bar_ret = close.pct_change()
    vol20 = bar_ret.rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).std()
    z_score = session_return / vol20.replace(0.0, np.nan)

    # Filtro de tendencia estructural.
    sma_trend = close.rolling(filtro_tendencia, min_periods=filtro_tendencia).mean()

    # ATR de 14 barras (solo usa el cierre de la barra PREVIA vía shift(1), pasado).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()

    # Barra "tardía" del viernes: uso de la hora propia de la barra, sin comparar
    # con barras futuras ni con estadísticos de toda la serie.
    late_bar = (hour >= _LATE_SESSION_HOUR) & is_friday

    raw_entries = late_bar & (z_score < umbral_debilidad) & (close > sma_trend)

    # Nivel de cierre del viernes en el momento de la entrada: se fija únicamente
    # en la barra de entrada y se propaga hacia adelante (ffill = solo pasado).
    entry_close_raw = pd.Series(np.where(raw_entries, close, np.nan), index=idx)
    entry_level = entry_close_raw.ffill()
    target_level = entry_level + objetivo_atr * atr14

    # Primera barra del lunes: compara con la barra ANTERIOR (shift(1), pasado).
    prev_weekday = weekday.shift(1)
    monday_first_bar = is_monday & (prev_weekday != 0)
    monday_first_bar = monday_first_bar.fillna(False)

    # Contador causal de barras desde la última reapertura de lunes (cumsum/cumcount
    # son expansivos: solo usan información hasta la fila actual).
    monday_era = monday_first_bar.cumsum()
    bars_since_monday = monday_era.groupby(monday_era).cumcount().astype(float)
    bars_since_monday[monday_era == 0] = np.nan

    out = pd.DataFrame(index=idx)
    out["session_return"] = session_return
    out["z_score"] = z_score
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["entry_level"] = entry_level
    out["target_level"] = target_level
    out["bars_since_monday"] = bars_since_monday
    out["raw_entries"] = raw_entries.astype(float)

    return out


def indicators(df, umbral_debilidad, filtro_tendencia, hold_bars, objetivo_atr):
    ind = _compute(df, umbral_debilidad, filtro_tendencia, hold_bars, objetivo_atr)
    return ind[["session_return", "z_score", "sma_trend", "atr14", "entry_level", "target_level", "bars_since_monday"]]


def generate_signals(df, umbral_debilidad, filtro_tendencia, hold_bars, objetivo_atr):
    ind = _compute(df, umbral_debilidad, filtro_tendencia, hold_bars, objetivo_atr)

    close = df["close"]

    entries = ind["raw_entries"].fillna(0.0).astype(bool)

    exit_by_time = ind["bars_since_monday"] == float(hold_bars)
    exit_by_time = exit_by_time.fillna(False)

    exit_by_target = close > ind["target_level"]
    exit_by_target = exit_by_target.fillna(False)

    exits = (exit_by_time | exit_by_target).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits