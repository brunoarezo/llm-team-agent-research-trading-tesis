import pandas as pd
import numpy as np

PARAM_SPACE = {
    "R": (1, 6, "int"),            # nº de barras de 15min que forman el rango de apertura (centro ~2)
    "b": (0.0, 0.5, "float"),      # buffer de ruptura en múltiplos de ATR(atr_period) (centro ~0.15)
    "g": (0.5, 3.0, "float"),      # objetivo de salida en múltiplos de la amplitud del rango (centro ~1.5)
    "vol_mult": (0.5, 2.0, "float"),   # múltiplo de la media de volumen de 20 barras exigido en la ruptura
    "atr_period": (5, 30, "int"),  # periodo del ATR usado para el buffer de ruptura (centro ~14)
}


def _opening_range(df, R):
    """Calcula high/low del rango de apertura de cada sesión usando solo
    información disponible hasta la barra actual (sin mirar al futuro)."""
    day = pd.Series(df.index.normalize(), index=df.index)
    bar_num = df.groupby(day).cumcount()

    is_or_window = bar_num < R
    high_masked = df["high"].where(is_or_window)
    low_masked = df["low"].where(is_or_window)

    or_high = high_masked.groupby(day).cummax().groupby(day).ffill()
    or_low = low_masked.groupby(day).cummin().groupby(day).ffill()

    return or_high, or_low, bar_num, day


def indicators(df, R, b, g, vol_mult, atr_period):
    or_high, or_low, bar_num, day = _opening_range(df, R)
    or_mid = (or_high + or_low) / 2.0
    or_width = or_high - or_low

    # ATR(atr_period) en 15min, solo con datos pasados (shift positivo)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Referencia de compresión: media de la amplitud del rango de apertura
    # de los últimos 20 días ANTERIORES (shift(1) evita usar el propio día)
    daily_or_width = or_width.groupby(day).last()
    daily_or_width_prior_avg = daily_or_width.shift(1).rolling(20, min_periods=5).mean()
    or_width_ref = day.map(daily_or_width_prior_avg)

    # Filtro de volumen: media de las 20 barras (actual + 19 pasadas)
    vol_avg = df["volume"].rolling(20, min_periods=20).mean()

    breakout_threshold = or_high + b * atr
    target_level = or_high + g * or_width

    out = pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "or_mid": or_mid,
            "or_width": or_width,
            "atr": atr,
            "breakout_threshold": breakout_threshold,
            "target_level": target_level,
            "vol_avg": vol_avg,
            "or_width_ref": or_width_ref,
            "bar_num": bar_num.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, R, b, g, vol_mult, atr_period):
    ind = indicators(df, R, b, g, vol_mult, atr_period)

    # Cutoff de cierre de sesión de contado japonesa (15:00 hora local del
    # índice) usando únicamente la marca de tiempo de la propia barra.
    hour = df.index.hour
    session_close = pd.Series(hour >= 15, index=df.index)

    past_or_window = ind["bar_num"] >= R
    compression_ok = ind["or_width"] < ind["or_width_ref"]
    volume_ok = df["volume"] > (vol_mult * ind["vol_avg"])
    breakout_ok = df["close"] > ind["breakout_threshold"]

    entries = (
        past_or_window
        & compression_ok
        & volume_ok
        & breakout_ok
        & ind["or_width_ref"].notna()
        & ind["atr"].notna()
    )
    entries = entries.fillna(False)

    stop_hit = df["low"] <= ind["or_mid"]
    target_hit = df["high"] >= ind["target_level"]

    exits = (stop_hit | target_hit | session_close).fillna(False)

    return entries.astype(bool), exits.astype(bool)