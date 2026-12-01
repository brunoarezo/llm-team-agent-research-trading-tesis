import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "A": (10, 40, "int"),
    "W": (80, 400, "int"),
    "q": (0.10, 0.40, "float"),
    "pos_pct": (0.55, 0.90, "float"),
    "H": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, A, W, q, pos_pct, H):
    tr = _true_range(df)
    atr = tr.rolling(window=A, min_periods=A).mean()

    # percentil del ATR actual dentro de su propia distribucion de los ultimos W valores,
    # usando solo datos ya cerrados (incluye la barra actual, no hay fuga a futuro)
    atr_quantile = atr.rolling(window=W, min_periods=W).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    # nivel de ruptura: maximo de las A barras PREVIAS (excluye la barra actual)
    breakout_level = df["high"].shift(1).rolling(window=A, min_periods=A).max()

    # posicion del cierre dentro del rango de la propia barra
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / bar_range

    # nivel de fallo de continuacion: minimo de las ultimas A/2 barras (incluye barra actual)
    half_a = max(2, int(round(A / 2)))
    failure_level = df["low"].rolling(window=half_a, min_periods=half_a).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_quantile"] = atr_quantile
    out["breakout_level"] = breakout_level
    out["close_position"] = close_position
    out["failure_level"] = failure_level
    return out


def generate_signals(df, A, W, q, pos_pct, H):
    ind = indicators(df, A, W, q, pos_pct, H)

    compression = ind["atr_quantile"] <= q
    breakout = df["close"] > ind["breakout_level"]
    strong_close = ind["close_position"] >= pos_pct

    entries = (compression & breakout & strong_close).fillna(False)

    continuation_failure = df["close"] < ind["failure_level"]
    breakout_failure = df["close"] < ind["breakout_level"]

    exits_signal = (continuation_failure | breakout_failure).fillna(False)

    # salida por tiempo: H barras desde cada entrada
    exits = exits_signal.copy()
    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    time_exit = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + H
        if j < n:
            time_exit[j] = True
    exits = (exits_signal.to_numpy() | time_exit)
    exits = pd.Series(exits, index=df.index)

    return entries, exits