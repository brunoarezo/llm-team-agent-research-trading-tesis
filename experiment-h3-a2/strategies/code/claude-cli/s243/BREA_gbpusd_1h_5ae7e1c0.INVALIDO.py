import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "comp_ratio": (0.3, 1.2, "float"),
    "hold_comp": (3, 25, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, range_n, atr_n, comp_ratio, hold_comp, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de consolidación medido HASTA la barra anterior (sin la actual).
    range_high = high.rolling(range_n).max().shift(1)
    range_low = low.rolling(range_n).min().shift(1)
    range_width = range_high - range_low

    # ATR clásico (Wilder simplificado con media móvil simple).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Compresión: amplitud del rango relativa al ATR.
    compression = range_width / atr

    # Número de barras consecutivas (incluyendo la actual) con compresión activa.
    is_compressed = compression < comp_ratio
    grp = (~is_compressed).cumsum()
    comp_streak = is_compressed.groupby(grp).cumsum()

    range_mid = (range_high + range_low) / 2.0
    breakout_target = range_high + range_width

    out = pd.DataFrame(
        {
            "range_high": range_high,
            "range_low": range_low,
            "range_width": range_width,
            "atr": atr,
            "compression": compression,
            "comp_streak": comp_streak,
            "range_mid": range_mid,
            "breakout_target": breakout_target,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_n, atr_n, comp_ratio, hold_comp, hold_max):
    close = df["close"]
    ind = indicators(df, range_n, atr_n, comp_ratio, hold_comp, hold_max)

    range_high = ind["range_high"]
    range_mid = ind["range_mid"]
    breakout_target = ind["breakout_target"]
    comp_streak = ind["comp_streak"]

    valid = range_high.notna() & breakout_target.notna()

    # La compresión debe haber estado activa ya en la barra anterior durante
    # al menos hold_comp barras (compresión prolongada previa a la ruptura),
    # y la barra actual rompe al cierre por encima del máximo del rango
    # medido hasta la barra anterior.
    prior_comp_ok = comp_streak.shift(1) >= hold_comp
    breakout = close > range_high

    entries = (prior_comp_ok & breakout & valid).fillna(False)

    # Niveles de referencia fijados en el momento de la entrada, propagados
    # hacia adelante mientras la posición esté abierta (sin usar información
    # futura: solo se usan valores ya calculados en la barra de entrada).
    entry_mid = range_mid.where(entries).ffill()
    entry_target = breakout_target.where(entries).ffill()

    # Barras transcurridas desde la última entrada (sin mirar al futuro).
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx

    fail_exit = close < entry_mid
    target_exit = close >= entry_target
    time_exit = bars_since_entry >= hold_max

    exits = (fail_exit | target_exit | time_exit).fillna(False)
    exits = exits & entry_idx.notna()

    return entries.astype(bool), exits.astype(bool)