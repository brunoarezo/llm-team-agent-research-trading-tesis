import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_atr_d": (5, 20, "int"),
    "k": (0.2, 2.0, "float"),
    "m": (0.5, 4.0, "float"),
}


def _daily_atr_and_prev_close(df, n_atr_d):
    # Agregación diaria a partir de las barras intradía, sin usar el rango
    # del propio día en curso (shift(1) al final).
    daily = df.resample("D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna(subset=["close"])

    prev_close_d = daily["close"].shift(1)
    tr_d = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close_d).abs(),
            (daily["low"] - prev_close_d).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # shift(1): el ATR diario disponible en la sesión D es el calculado con
    # información hasta el cierre de D-1 (nunca el rango del propio día D).
    atr_d = tr_d.rolling(n_atr_d, min_periods=n_atr_d).mean().shift(1)
    return atr_d, prev_close_d


def indicators(df, n_atr, n_atr_d, k, m):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    minute = df.index.minute
    is_1530 = (hour == 15) & (minute == 30)  # cierre de la barra 15:00-15:30
    is_1600 = (hour == 16) & (minute == 0)   # cierre de la barra 15:30-16:00

    prev_close_bar = close.shift(1)
    tr30 = pd.concat(
        [
            high - low,
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr30 = tr30.rolling(n_atr, min_periods=n_atr).mean()

    # Retorno del tramo de apertura americana: solo tiene sentido en la
    # barra 16:00, donde prev_close_bar es el close de la barra 15:30.
    r = (close - prev_close_bar) / prev_close_bar

    day_key = pd.Series(df.index.normalize(), index=df.index)
    atr_d, prev_close_d = _daily_atr_and_prev_close(df, n_atr_d)
    atr_diario = day_key.map(atr_d.to_dict())
    close_sesion_previa = day_key.map(prev_close_d.to_dict())

    # Nivel de referencia (close de 15:30) propagado hacia adelante dentro
    # del mismo día: antes de 15:30 es NaN, desde 15:30 en adelante ese
    # mismo día queda fijo en close_15:30.
    close_1530 = close.where(is_1530)
    ref_level = close_1530.groupby(day_key).ffill()

    gap_apertura = (ref_level - close_sesion_previa).abs()

    out = pd.DataFrame(index=df.index)
    out["r_apertura_us"] = r
    out["atr30"] = atr30
    out["atr_diario"] = atr_diario
    out["ref_level_close_1530"] = ref_level
    out["close_sesion_previa"] = close_sesion_previa
    out["gap_apertura"] = gap_apertura
    out["umbral_caida"] = -k * atr30 / close
    out["umbral_gap"] = m * atr_diario
    return out


def generate_signals(df, n_atr, n_atr_d, k, m):
    ind = indicators(df, n_atr, n_atr_d, k, m)
    close = df["close"]

    hour = df.index.hour
    minute = df.index.minute
    is_1600 = (hour == 16) & (minute == 0)
    is_1730 = (hour == 17) & (minute == 30)
    ventana_exit = (hour == 16) | ((hour == 17) & (minute <= 30))

    r = ind["r_apertura_us"]
    atr30 = ind["atr30"]
    atr_diario = ind["atr_diario"]
    gap_apertura = ind["gap_apertura"]
    ref_level = ind["ref_level_close_1530"]

    caida_fuerte = r < (-k * atr30 / close)
    filtro_gap_ok = gap_apertura < (m * atr_diario)

    entries = (
        is_1600
        & caida_fuerte
        & filtro_gap_ok
        & atr30.notna()
        & atr_diario.notna()
    )
    entries = entries.fillna(False)

    recuperacion = close >= ref_level
    exits = ventana_exit & ref_level.notna() & (recuperacion | is_1730)
    exits = exits.fillna(False)

    return entries, exits