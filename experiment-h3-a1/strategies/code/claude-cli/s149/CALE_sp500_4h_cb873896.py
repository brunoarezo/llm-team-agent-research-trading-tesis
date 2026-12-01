import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 20, "int"),
    "exit_hour": (0, 20, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _build_components(df, entry_hour, exit_hour, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- ATR causal (solo pasado) ---
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)   # Martes=1, Jueves=3
    hour = pd.Series(df.index.hour, index=df.index)
    week_id = df.index.to_period("W")

    # --- Candidatos de entrada: martes, hora >= entry_hour, una por semana ---
    entry_candidate = (dow == 1) & (hour >= entry_hour)
    entry_cum = entry_candidate.groupby(week_id).cumsum()
    entries = entry_candidate & (entry_cum == 1)

    # --- Candidatos de salida por tiempo: jueves, hora >= exit_hour, una por semana ---
    exit_time_candidate = (dow == 3) & (hour >= exit_hour)
    exit_time_cum = exit_time_candidate.groupby(week_id).cumsum()
    exits_time = exit_time_candidate & (exit_time_cum == 1)

    # --- Estado "en posición" a partir de entradas y salidas por tiempo (causal) ---
    pos_marker = pd.Series(np.nan, index=df.index)
    pos_marker[entries] = 1.0
    pos_marker[exits_time] = 0.0
    in_trade = pos_marker.ffill().fillna(0.0).astype(bool)

    # --- Precio y ATR de entrada, propagados hacia adelante (solo pasado) ---
    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()

    stop_level = entry_price - stop_atr * entry_atr
    dist_to_stop = close - stop_level

    stop_triggered = in_trade & close.notna() & stop_level.notna() & (close <= stop_level)

    return {
        "atr": atr,
        "entry_price": entry_price,
        "stop_level": stop_level,
        "dist_to_stop": dist_to_stop,
        "in_trade": in_trade,
        "entries": entries,
        "exits_time": exits_time,
        "stop_triggered": stop_triggered,
        "hour": hour,
        "dow": dow,
    }


def indicators(df, entry_hour, exit_hour, atr_n, stop_atr):
    comp = _build_components(df, entry_hour, exit_hour, atr_n, stop_atr)
    out = pd.DataFrame(
        {
            "atr": comp["atr"],
            "entry_price": comp["entry_price"],
            "stop_level": comp["stop_level"],
            "dist_to_stop": comp["dist_to_stop"],
            "hour": comp["hour"].astype(float),
            "dow": comp["dow"].astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, exit_hour, atr_n, stop_atr):
    comp = _build_components(df, entry_hour, exit_hour, atr_n, stop_atr)

    entries = comp["entries"].fillna(False).astype(bool)
    exits = (comp["exits_time"] | comp["stop_triggered"]).fillna(False).astype(bool)

    return entries, exits