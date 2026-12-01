import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_window": (5, 40, "int"),
    "ma_window": (10, 40, "int"),
    "gap_thresh": (0.0, 0.75, "float"),
    "exit_thresh": (-0.5, 0.0, "float"),
}


def indicators(df, gap_window, ma_window, gap_thresh, exit_thresh):
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    # Detectar barras que inician nueva sesión (fecha distinta a la barra previa)
    dates = df.index.normalize()
    prev_dates = pd.Series(dates, index=df.index).shift(1)
    is_new_session = (pd.Series(dates, index=df.index) != prev_dates) & prev_dates.notna()

    # Retorno overnight: solo definido en barras de inicio de sesión, 0 en el resto
    gap = (open_ / prev_close - 1.0).where(is_new_session, 0.0)

    # Suma acumulada de los últimos gap_window retornos overnight registrados
    G = gap.rolling(window=gap_window, min_periods=gap_window).sum()

    # Desviación típica de g sobre las últimas 60 observaciones (de la serie de gaps, incluyendo ceros)
    s = gap.rolling(window=60, min_periods=60).std(ddof=0)

    scale = s * math.sqrt(gap_window)
    entry_level = gap_thresh * scale
    exit_level = exit_thresh * scale

    ma_close = close.rolling(window=ma_window, min_periods=ma_window).mean()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["G"] = G
    out["s"] = s
    out["entry_level"] = entry_level
    out["exit_level"] = exit_level
    out["ma_close"] = ma_close
    out["above_ma"] = close > ma_close
    return out


def generate_signals(df, gap_window, ma_window, gap_thresh, exit_thresh):
    ind = indicators(df, gap_window, ma_window, gap_thresh, exit_thresh)

    valid = ind["G"].notna() & ind["entry_level"].notna() & ind["exit_level"].notna() & ind["ma_close"].notna()

    entries = (ind["G"] > ind["entry_level"]) & ind["above_ma"] & valid
    exits = (ind["G"] < ind["exit_level"]) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits