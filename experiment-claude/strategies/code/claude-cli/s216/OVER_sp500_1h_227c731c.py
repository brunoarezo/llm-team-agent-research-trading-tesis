import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),       # longitud de la media de medio plazo (en barras horarias)
    "slope_n": (5, 60, "int"),      # barras atrás contra las que se compara la media para exigir pendiente positiva
    "entry_hour": (14, 22, "int"),  # hora (índice del dataframe) que representa el cierre de la sesión de contado
    "exit_hour": (8, 16, "int"),    # hora (índice del dataframe) que representa la reapertura de la sesión de contado
}


def indicators(df, ma_n, slope_n, entry_hour, exit_hour):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ma_ref = ma.shift(slope_n)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["ma_slope"] = ma - ma_ref
    out["close_vs_ma"] = close - ma
    out["hour"] = hour.astype(float)
    out["is_entry_hour"] = (hour == entry_hour).astype(float)
    out["is_exit_hour"] = (hour == exit_hour).astype(float)

    return out


def generate_signals(df, ma_n, slope_n, entry_hour, exit_hour):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ma_ref = ma.shift(slope_n)

    hour = df.index.hour

    trend_up = (ma > ma_ref) & ma.notna() & ma_ref.notna()
    above_ma = (close > ma) & ma.notna()

    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)
    is_exit_hour = pd.Series(hour == exit_hour, index=df.index)

    entries = is_entry_hour & above_ma & trend_up
    exits = is_exit_hour

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits