import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_corto": (10, 40, "int"),
    "sma_largo": (60, 150, "int"),
    "pullback_n": (3, 15, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_umbral": (35.0, 55.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, sma_corto, sma_largo, pullback_n, rsi_n, rsi_umbral):
    close = df["close"]

    sma_short = close.rolling(sma_corto).mean()
    sma_long = close.rolling(sma_largo).mean()

    # mínimo de los pullback_n cierres ANTERIORES a la barra actual (excluye la actual)
    rolling_min_prev = close.shift(1).rolling(pullback_n).min()

    rsi = _rsi(close, rsi_n)

    regime_up = sma_short > sma_long
    pullback_price = close < rolling_min_prev
    pullback_rsi = rsi < rsi_umbral
    pullback = pullback_price | pullback_rsi
    above_long = close > sma_long

    out = pd.DataFrame(index=df.index)
    out["sma_short"] = sma_short
    out["sma_long"] = sma_long
    out["rolling_min_prev"] = rolling_min_prev
    out["rsi"] = rsi
    out["regime_up"] = regime_up
    out["pullback"] = pullback
    out["above_long"] = above_long

    return out


def generate_signals(df, sma_corto, sma_largo, pullback_n, rsi_n, rsi_umbral):
    ind = indicators(df, sma_corto, sma_largo, pullback_n, rsi_n, rsi_umbral)
    close = df["close"]

    setup = ind["regime_up"] & ind["pullback"] & ind["above_long"]

    entries = setup.fillna(False)

    exit_resolved = close > ind["sma_short"]
    exit_break = close < ind["sma_long"]
    exits = (exit_resolved | exit_break).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits