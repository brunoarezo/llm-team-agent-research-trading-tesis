import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (10, 60, "int"),
    "r_umbral": (1.0, 3.0, "float"),
}

# Minutos del dia (hora*60+minuto) que deben quedar cubiertos por la barra:
#   - 09:00 -> barra de la primera hora de la sesion en efectivo (09:00-10:00 CET)
#   - 15:30 -> barra que cubre la apertura de la sesion americana (15:30-16:30 CET)
_FIRST_HOUR_TARGET_MIN = 9 * 60
_US_OPEN_TARGET_MIN = 15 * 60 + 30


def _covers(index, target_min):
    """True en la barra de 1h cuyo intervalo [inicio, inicio+60) contiene target_min."""
    minute_of_day = index.hour * 60 + index.minute
    return (minute_of_day <= target_min) & (target_min < minute_of_day + 60)


def indicators(df, n_dias, r_umbral):
    idx = df.index

    is_first_hour = _covers(idx, _FIRST_HOUR_TARGET_MIN)
    is_us_open = _covers(idx, _US_OPEN_TARGET_MIN)

    bar_range = df["high"] - df["low"]
    bar_bullish = (df["close"] > df["open"]).astype(float)

    # Series que solo llevan valor en la barra de la primera hora de cada dia
    # (NaN en el resto), para poder construir estadisticos "por dia" sin usar
    # informacion futura.
    first_hour_range = bar_range.where(is_first_hour)
    first_hour_vol = df["volume"].where(is_first_hour)
    first_hour_low = df["low"].where(is_first_hour)
    first_hour_open = df["open"].where(is_first_hour)
    first_hour_close = df["close"].where(is_first_hour)

    # Version "propagada" (ffill) para poder comparar durante el resto de la
    # sesion contra el valor de la primera hora del dia en curso.
    first_hour_range_ff = first_hour_range.ffill()
    first_hour_vol_ff = first_hour_vol.ffill()
    first_hour_low_ff = first_hour_low.ffill()
    first_hour_open_ff = first_hour_open.ffill()
    first_hour_close_ff = first_hour_close.ffill()

    # Serie compacta con un valor por dia (solo en la barra de la primera hora).
    fh_range_daily = first_hour_range.dropna()
    fh_vol_daily = first_hour_vol.dropna()

    # Media/mediana de los ultimos n_dias, excluyendo el dia en curso mediante
    # shift(1) ANTES de volver a expandir sobre el indice completo: en la
    # propia barra de la primera hora de hoy solo se conoce lo ocurrido en
    # dias anteriores.
    avg_range_daily = fh_range_daily.rolling(n_dias, min_periods=n_dias).mean().shift(1)
    median_vol_daily = fh_vol_daily.rolling(n_dias, min_periods=n_dias).median().shift(1)

    avg_range_N = avg_range_daily.reindex(df.index).ffill()
    median_vol_N = median_vol_daily.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["is_first_hour"] = is_first_hour.astype(float)
    out["is_us_open"] = is_us_open.astype(float)
    out["bar_range"] = bar_range
    out["bar_bullish"] = bar_bullish
    out["first_hour_range_ff"] = first_hour_range_ff
    out["first_hour_vol_ff"] = first_hour_vol_ff
    out["first_hour_low_ff"] = first_hour_low_ff
    out["first_hour_open_ff"] = first_hour_open_ff
    out["first_hour_close_ff"] = first_hour_close_ff
    out["avg_range_N"] = avg_range_N
    out["median_vol_N"] = median_vol_N

    return out


def generate_signals(df, n_dias, r_umbral):
    ind = indicators(df, n_dias, r_umbral)

    is_first_hour = ind["is_first_hour"].astype(bool)
    is_us_open = ind["is_us_open"].astype(bool)

    # --- Entrada -----------------------------------------------------
    bullish = df["close"] > df["open"]
    range_ok = (df["high"] - df["low"]) > (r_umbral * ind["avg_range_N"])
    vol_ok = df["volume"] > ind["median_vol_N"]

    entries = (is_first_hour & bullish & range_ok & vol_ok).fillna(False)

    # --- Ventana de la sesion (desde la barra de la primera hora hasta
    # la barra que cubre la apertura americana, ambas incluidas) --------
    day = df.index.floor("D")
    started = (is_first_hour.groupby(day).cumsum() > 0)
    finished = (is_us_open.groupby(day).cumsum() > 0) & (~is_us_open)
    in_window = started & (~finished)

    # --- Invalidacion: el precio perfora el minimo de la barra de la
    # primera hora del dia en curso -------------------------------------
    invalidation = in_window & (df["low"] < ind["first_hour_low_ff"])

    # --- Salida programada: cierre de la barra que cubre la apertura
    # de la sesion americana --------------------------------------------
    exit_us_open = is_us_open

    exits = (invalidation | exit_us_open).fillna(False)

    return entries.astype(bool), exits.astype(bool)