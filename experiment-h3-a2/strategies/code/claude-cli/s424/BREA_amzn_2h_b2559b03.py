import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "margen_atr": (0.0, 0.5, "float"),
    "min_rango_frac": (0.2, 1.5, "float"),
    "max_rango_frac": (1.5, 4.0, "float"),
    "atr_mult_stop": (0.5, 3.5, "float"),
}

_ATR_PERIOD = 14


def _atr(df):
    prev_close = df["close"].shift(1)  # solo pasado
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    return atr


def indicators(df, margen_atr, min_rango_frac, max_rango_frac, atr_mult_stop):
    atr = _atr(df)

    # Día calendario de cada barra (metadato de calendario, no precio futuro)
    day = pd.Series(df.index.normalize(), index=df.index)

    # Posición de la barra dentro del día: 0 = primera barra de la sesión.
    # cumcount() es causal: para la barra i solo usa el orden de las barras
    # anteriores hasta i dentro del mismo día, nunca barras posteriores.
    bar_num = df.groupby(day).cumcount()

    # Rango de la PRIMERA barra del día (no el rango de todo el día).
    # transform('first') toma el valor de la primera fila cronológica de cada
    # grupo: esa fila ya ocurrió (es <= la barra actual), así que nunca es
    # información futura, ni siquiera para la propia primera barra (usa solo
    # su propio dato).
    first_bar_high = df.groupby(day)["high"].transform("first")
    first_bar_low = df.groupby(day)["low"].transform("first")
    first_bar_atr = atr.groupby(day).transform("first")

    day_range = first_bar_high - first_bar_low
    day_range_frac = day_range / first_bar_atr.replace(0.0, np.nan)

    # Nivel de ruptura: máximo de la primera barra + margen en unidades de ATR actual.
    breakout_level = first_bar_high + margen_atr * atr

    # Máximo de cierres desde el inicio de la sesión hasta la barra actual
    # (cummax dentro del día, causal: solo mira hacia atrás dentro del día).
    running_max_close = df.groupby(day)["close"].cummax()
    stop_level = running_max_close - atr_mult_stop * atr

    # Última barra de la sesión: se identifica por la hora de la propia marca
    # temporal de la barra (metadato de calendario/horario de mercado,
    # conocido de antemano, no un dato de precio futuro), comparada contra la
    # hora máxima que aparece en todo el histórico de horarios de sesión.
    bar_time = pd.Series(df.index.time, index=df.index)
    last_session_time = bar_time.max()
    is_last_bar = bar_time.eq(last_session_time)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_num"] = bar_num.astype(float)
    out["first_bar_high"] = first_bar_high
    out["first_bar_low"] = first_bar_low
    out["day_range_frac"] = day_range_frac
    out["breakout_level"] = breakout_level
    out["running_max_close"] = running_max_close
    out["stop_level"] = stop_level
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, margen_atr, min_rango_frac, max_rango_frac, atr_mult_stop):
    ind = indicators(df, margen_atr, min_rango_frac, max_rango_frac, atr_mult_stop)

    valid = ind["atr"].notna() & ind["day_range_frac"].notna()
    not_first_bar = ind["bar_num"] >= 1

    rango_ok = (ind["day_range_frac"] >= min_rango_frac) & (
        ind["day_range_frac"] <= max_rango_frac
    )

    entries = (
        valid
        & not_first_bar
        & rango_ok
        & (df["close"] > ind["breakout_level"])
    ).fillna(False)

    exits = (
        (ind["is_last_bar"] > 0.5)
        | (df["close"] < ind["stop_level"])
        | (df["close"] < ind["first_bar_high"])
    ).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits