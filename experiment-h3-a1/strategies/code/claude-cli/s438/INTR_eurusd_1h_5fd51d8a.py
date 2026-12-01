import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (12, 21, "int"),
    "exit_hour": (2, 10, "int"),
    "min_eu_drop": (0.0, 0.5, "float"),
    "atr_stop_mult": (1.0, 99.0, "float"),
}


def _atr(df, n=24):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, entry_hour, exit_hour, min_eu_drop, atr_stop_mult):
    close = df["close"]
    hours = df.index.hour

    # Close de la barra de exit_hour (apertura europea), propagado hacia
    # adelante solo con información ya conocida (causal).
    exit_hour_close_raw = pd.Series(
        np.where(hours == exit_hour, close.values, np.nan), index=df.index
    )
    exit_hour_close = exit_hour_close_raw.ffill()

    # Retorno acumulado durante el tramo europeo: desde el close de
    # exit_hour (apertura) hasta el close de entry_hour (cierre europeo),
    # ambos ya conocidos en el momento de evaluar la barra entry_hour.
    eu_return = close / exit_hour_close - 1.0

    atr = _atr(df, 24)

    is_entry_hour = hours == entry_hour
    drop_ok = eu_return <= (-min_eu_drop / 100.0)
    entry_signal = is_entry_hour & drop_ok

    entry_price = close.where(entry_signal).ffill()
    stop_level = entry_price - atr_stop_mult * atr

    out = pd.DataFrame(index=df.index)
    out["eu_return"] = eu_return
    out["atr"] = atr
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    return out


def generate_signals(df, entry_hour, exit_hour, min_eu_drop, atr_stop_mult):
    ind = indicators(df, entry_hour, exit_hour, min_eu_drop, atr_stop_mult)
    hours = df.index.hour

    is_entry_hour = hours == entry_hour
    drop_ok = ind["eu_return"] <= (-min_eu_drop / 100.0)
    entries = (is_entry_hour & drop_ok).fillna(False)

    is_exit_hour = hours == exit_hour
    has_open_ref = ind["entry_price"].notna()
    stop_hit = (df["close"] < ind["stop_level"]) & has_open_ref

    exits = (is_exit_hour | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits