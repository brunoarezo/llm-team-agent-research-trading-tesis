import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_open": (20, 23, "int"),
    "h_close": (5, 10, "int"),
    "n_vol": (10, 60, "int"),
    "n_trend": (30, 200, "int"),
    "drop_k": (0.3, 2.5, "float"),
}


def _night_bar_count(h_open, h_close):
    # Número de barras horarias entre el cierre de sesión previa (h_close)
    # y la apertura objetivo (h_open), dentro del mismo ciclo de 24h.
    n = (h_open - h_close) % 24
    if n <= 0:
        n = 24
    return n


def indicators(df, h_open, h_close, n_vol, n_trend, drop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_night = _night_bar_count(h_open, h_close)

    log_close = np.log(close)
    # Desplazamiento del tramo de baja liquidez: log(close) - log(close[n_night barras atrás])
    d = log_close - log_close.shift(n_night)

    # Volatilidad relativa reciente (rango/close), suavizada, solo con datos pasados
    rng_rel = (high - low) / close
    v = rng_rel.rolling(window=n_vol, min_periods=n_vol).mean()

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    hour = df.index.hour
    is_open_bar = pd.Series(hour == h_open, index=df.index)
    is_close_bar = pd.Series(hour == h_close, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["d"] = d
    out["v"] = v
    out["sma_trend"] = sma_trend
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["drop_threshold"] = -drop_k * v
    return out


def generate_signals(df, h_open, h_close, n_vol, n_trend, drop_k):
    ind = indicators(df, h_open, h_close, n_vol, n_trend, drop_k)
    close = df["close"]

    d = ind["d"]
    v = ind["v"]
    sma_trend = ind["sma_trend"]
    is_open_bar = ind["is_open_bar"]
    is_close_bar = ind["is_close_bar"]

    valid = d.notna() & v.notna() & sma_trend.notna()

    entries = (
        valid
        & is_open_bar
        & (d < -drop_k * v)
        & (close > sma_trend)
    )
    entries = entries.fillna(False)

    exits = (is_close_bar & valid).fillna(False)

    return entries, exits