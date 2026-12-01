import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "hold_horas": (2, 8, "int"),
    "trend_ma": (50, 150, "int"),
    "exit_ma": (10, 30, "int"),
}


def indicators(df, hora_entrada, hold_horas, trend_ma, exit_ma):
    close = df["close"]

    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()
    exit_sma = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    exit_hour = (hora_entrada + hold_horas) % 24

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["exit_sma"] = exit_sma
    out["hour_of_day"] = hour_of_day
    out["entry_hour_flag"] = (hour_of_day == hora_entrada).astype(int)
    out["exit_hour_flag"] = (hour_of_day == exit_hour).astype(int)
    out["trend_ok"] = (close > trend_sma).astype(int)
    out["below_exit_sma"] = (close < exit_sma).astype(int)

    return out


def generate_signals(df, hora_entrada, hold_horas, trend_ma, exit_ma):
    close = df["close"]

    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()
    exit_sma = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    hour_of_day = pd.Series(df.index.hour, index=df.index)
    exit_hour = (hora_entrada + hold_horas) % 24

    # Todas las condiciones usan la barra previa ya cerrada.
    prev_close = close.shift(1)
    prev_trend_sma = trend_sma.shift(1)
    prev_exit_sma = exit_sma.shift(1)

    is_entry_hour = hour_of_day == hora_entrada
    trend_ok = prev_close > prev_trend_sma

    entries = (is_entry_hour & trend_ok).fillna(False)

    is_exit_hour = hour_of_day == exit_hour
    below_exit_sma = (prev_close < prev_exit_sma).fillna(False)

    exits = (is_exit_hour | below_exit_sma).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits