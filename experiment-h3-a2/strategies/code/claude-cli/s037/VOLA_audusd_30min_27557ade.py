import pandas as pd
import numpy as np

PARAM_SPACE = {
    "f": (0.3, 1.3, "float"),
    "m": (0.5, 2.5, "float"),
    "atr_period": (10, 30, "int"),
}


def _asian_range_causal(df):
    """
    Construye, de forma causal, el máximo y el mínimo del rango asiático
    (00:00-07:00 UTC) de cada día:
      - Durante la propia sesión asiática el valor es el máximo/mínimo
        acumulado SOLO hasta la barra actual (parcial, va creciendo).
      - Fuera de la sesión asiática (>=07:00) el valor queda congelado en
        el máximo/mínimo final ya completado, mediante forward-fill
        limitado al mismo día natural (nunca cruza a otro día).
    Esto evita cualquier fuga de información: ninguna barra usa datos de
    barras posteriores a ella misma.
    """
    day = df.index.normalize()
    day = pd.Series(day, index=df.index)
    hour = df.index.hour
    asian_mask = hour < 7

    high_masked = df["high"].where(asian_mask)
    low_masked = df["low"].where(asian_mask)

    running_high = high_masked.groupby(day).cummax()
    running_low = low_masked.groupby(day).cummin()

    asian_high = running_high.groupby(day).ffill()
    asian_low = running_low.groupby(day).ffill()

    return asian_high, asian_low, day, hour


def _daily_atr_prev(df, atr_period, day):
    """
    ATR diario (True Range clásico) calculado sobre velas diarias
    reconstruidas a partir de las barras de 30min, desplazado un día
    completo hacia atrás (shift(1) sobre la serie DIARIA, no sobre la
    intradía) para que, al mapearlo de vuelta a cada barra del día
    en curso, solo contenga información de días ya cerrados.
    """
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()
    prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close).abs()
    tr3 = (daily_low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    return day.map(atr_prev)


def indicators(df, f, m, atr_period):
    atr_period = int(atr_period)

    asian_high, asian_low, day, hour = _asian_range_causal(df)
    atr_daily_prev = _daily_atr_prev(df, atr_period, day)

    asian_range = asian_high - asian_low
    asian_mid = (asian_high + asian_low) / 2.0
    target_level = asian_high + m * asian_range
    compression_ratio = asian_range / atr_daily_prev

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["asian_mid"] = asian_mid
    out["atr_daily_prev"] = atr_daily_prev
    out["target_level"] = target_level
    out["compression_ratio"] = compression_ratio
    return out


def generate_signals(df, f, m, atr_period):
    ind = indicators(df, f, m, atr_period)
    day = pd.Series(df.index.normalize(), index=df.index)
    hour = df.index.hour

    entry_window = (hour >= 7) & (hour < 11)
    exit_hour = hour == 20

    compression_ok = ind["asian_range"] < (f * ind["atr_daily_prev"])
    raw_breakout = (df["close"] > ind["asian_high"]) & entry_window & compression_ok
    raw_breakout = raw_breakout.fillna(False)

    # Solo la primera barra de ruptura del día cuenta como entrada.
    breakout_count = raw_breakout.astype(int).groupby(day).cumsum()
    entries = raw_breakout & (breakout_count == 1)
    entries = entries.fillna(False).astype(bool)

    false_break_exit = (df["close"] < ind["asian_mid"]).fillna(False)
    target_exit = (df["close"] >= ind["target_level"]).fillna(False)
    time_exit = pd.Series(exit_hour, index=df.index)

    exits = (false_break_exit | target_exit | time_exit).fillna(False).astype(bool)

    return entries, exits