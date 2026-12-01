import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_tendencia": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "hold_bars": (1, 4, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, sma_tendencia, atr_n, atr_mult, hold_bars):
    sma = df["close"].rolling(sma_tendencia, min_periods=sma_tendencia).mean()

    tr = _true_range(df)
    atr_avg = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median_200 = atr_avg.rolling(200, min_periods=20).median()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma
    out["atr_avg"] = atr_avg
    out["atr_median_200"] = atr_median_200
    out["atr_ratio"] = atr_avg / atr_median_200
    out["hour"] = hour
    return out


def generate_signals(df, sma_tendencia, atr_n, atr_mult, hold_bars):
    ind = indicators(df, sma_tendencia, atr_n, atr_mult, hold_bars)

    hour = ind["hour"]

    # Última barra de la sesión regular de EE.UU. (barra de las 15:00, que
    # cubre 15:00-16:00, cierre de mercado) -> hora fija, sin mirar al futuro.
    is_last_bar_session = hour == 15

    # Primera barra de la sesión siguiente es hour == 9 (apertura ~9:30).
    # hold_bars pequeño desplaza la salida unas pocas barras tras la apertura,
    # sin llegar nunca a solaparse con la hora de entrada (15).
    exit_hour = 9 + (hold_bars - 1)
    is_exit_bar = hour == exit_hour

    trend_ok = df["close"] > ind["sma_tendencia"]
    vol_ok = ind["atr_ratio"] <= atr_mult

    entries = is_last_bar_session & trend_ok & vol_ok
    exits = is_exit_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits