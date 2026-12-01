import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (1, 8, "int"),     # nº de barras de 15min que forman el rango de apertura
    "r_max": (0.1, 2.0, "float"),  # ancho máximo del rango de apertura, en múltiplos de ATR(14) diario
    "s": (0.05, 2.0, "float"),     # stop de invalidación, en múltiplos de ATR(14) diario
    "atr_period": (5, 30, "int"),  # nº de días para el ATR diario
}


def _compute(df, n_barras, r_max, s, atr_period):
    """Cálculos comunes a indicators() y generate_signals(). Sin usar información futura:
    - el rango de apertura solo usa las primeras n_barras barras de CADA día (pasado para
      cualquier barra elegible posterior),
    - el ATR diario usado en una sesión es el calculado con días ANTERIORES (shift(1)).
    """
    date_key = df.index.normalize()

    grp_close = df.groupby(date_key)["close"]
    bar_num = grp_close.cumcount()
    day_size = grp_close.transform("size")

    or_high_raw = df.groupby(date_key)["high"].transform(lambda x: x.iloc[:n_barras].max())
    or_low_raw = df.groupby(date_key)["low"].transform(lambda x: x.iloc[:n_barras].min())

    # Elegible = barras estrictamente posteriores a las n_barras que forman el rango
    eligible = bar_num >= n_barras

    # --- ATR(14) diario, conocido antes de que empiece la sesión actual ---
    daily = df.resample("D").agg({"high": "max", "low": "min", "close": "last"}).dropna(how="all")
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_daily_shifted = atr_daily.shift(1)  # solo días ya cerrados antes de la sesión actual

    atr_map = atr_daily_shifted.reindex(date_key)
    atr_map.index = df.index

    or_high = or_high_raw.where(eligible)
    or_low = or_low_raw.where(eligible)
    or_width = (or_high_raw - or_low_raw).where(eligible)
    stop_level = (or_high_raw - s * atr_map).where(eligible)
    range_limit = r_max * atr_map

    return {
        "bar_num": bar_num,
        "day_size": day_size,
        "eligible": eligible,
        "or_high": or_high,
        "or_low": or_low,
        "or_width": or_width,
        "atr": atr_map,
        "range_limit": range_limit.where(eligible),
        "stop_level": stop_level,
        "date_key": date_key,
        "or_high_raw": or_high_raw,
    }


def indicators(df, n_barras, r_max, s, atr_period):
    c = _compute(df, n_barras, r_max, s, atr_period)
    out = pd.DataFrame(index=df.index)
    out["or_high"] = c["or_high"]
    out["or_low"] = c["or_low"]
    out["or_width"] = c["or_width"]
    out["atr_daily"] = c["atr"]
    out["range_limit"] = c["range_limit"]
    out["stop_level"] = c["stop_level"]
    out["bar_num"] = c["bar_num"]
    out["eligible"] = c["eligible"].astype(float)
    return out


def generate_signals(df, n_barras, r_max, s, atr_period):
    c = _compute(df, n_barras, r_max, s, atr_period)

    eligible = c["eligible"]
    or_high_raw = c["or_high_raw"]
    or_width = c["or_width"]
    range_limit = r_max * c["atr"]
    stop_level = c["stop_level"]
    date_key = c["date_key"]
    bar_num = c["bar_num"]
    day_size = c["day_size"]

    # Condición de ruptura: cierre por encima del máximo del rango y rango no demasiado ancho
    raw_break = eligible & (df["close"] > or_high_raw) & (or_width < range_limit)
    raw_break = raw_break.fillna(False)

    # Solo la PRIMERA ruptura de cada sesión: nº de rupturas estrictamente anteriores == 0
    prior_breaks = raw_break.astype(int).groupby(date_key).cumsum() - raw_break.astype(int)
    entries = (raw_break & (prior_breaks == 0)).fillna(False)

    # Salidas: última barra de la sesión, o cierre por debajo del stop de invalidación
    last_bar = bar_num == (day_size - 1)
    stop_hit = (eligible & (df["close"] < stop_level)).fillna(False)
    exits = (last_bar | stop_hit).fillna(False)

    entries = entries.astype(bool).reindex(df.index, fill_value=False)
    exits = exits.astype(bool).reindex(df.index, fill_value=False)

    return entries, exits