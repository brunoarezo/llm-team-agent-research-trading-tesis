import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (4, 11, "int"),
    "hora_cierre": (14, 22, "int"),
    "tendencia_n": (5, 60, "int"),
    "hold_max": (8, 40, "int"),
    "min_retorno": (-0.5, 0.5, "float"),
}


def indicators(df, hora_apertura, hora_cierre, tendencia_n, hold_max, min_retorno):
    hour = df.index.hour
    open_hour = hora_apertura % 24

    is_open_bar = (hour == open_hour)
    day = df.index.normalize()

    open_close_raw = df["close"].where(is_open_bar)
    session_open_close = open_close_raw.groupby(day).ffill()

    session_return_pct = (df["close"] / session_open_close - 1.0) * 100.0
    sma_tendencia = df["close"].rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    out = pd.DataFrame(index=df.index)
    out["session_open_close"] = session_open_close
    out["session_return_pct"] = session_return_pct
    out["sma_tendencia"] = sma_tendencia
    return out


def generate_signals(df, hora_apertura, hora_cierre, tendencia_n, hold_max, min_retorno):
    ind = indicators(df, hora_apertura, hora_cierre, tendencia_n, hold_max, min_retorno)

    hour = df.index.hour
    open_hour = hora_apertura % 24
    close_hour = (hora_cierre - 1) % 24

    is_entry_bar = (hour == close_hour)
    trend_up = (df["close"] > ind["sma_tendencia"]).to_numpy()
    return_positive = (ind["session_return_pct"] > min_retorno).to_numpy()

    entries_bool = is_entry_bar & trend_up & return_positive
    entries = pd.Series(entries_bool, index=df.index)

    n = len(df)
    idx_arr = np.arange(n)

    entry_positions = np.where(entries_bool, idx_arr, np.nan)
    entry_positions_ffill = pd.Series(entry_positions, index=df.index).ffill().to_numpy()

    has_entry = ~np.isnan(entry_positions_ffill)
    bars_since_entry = idx_arr - entry_positions_ffill
    hold_exceeded = has_entry & (bars_since_entry >= hold_max)

    is_exit_time = (hour == open_hour)

    exits_bool = is_exit_time | hold_exceeded
    exits_bool = exits_bool & (~entries_bool)
    exits = pd.Series(exits_bool, index=df.index)

    return entries, exits