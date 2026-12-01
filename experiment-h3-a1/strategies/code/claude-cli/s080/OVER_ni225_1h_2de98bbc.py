import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (11, 19, "int"),
    "hora_apertura": (5, 13, "int"),
    "trend_n": (5, 60, "int"),
    "trend_umbral": (-5.0, 5.0, "float"),
}


def indicators(df, hora_cierre, hora_apertura, trend_n, trend_umbral):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()
    pct_dist_sma = (close / sma_trend - 1.0) * 100.0

    hour = pd.Series(df.index.hour, index=df.index)

    is_close_bar = (hour == hora_cierre).astype(float)
    is_open_window = ((hour >= hora_apertura) & (hour < hora_cierre)).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "pct_dist_sma": pct_dist_sma,
            "hour": hour.astype(float),
            "is_close_bar": is_close_bar,
            "is_open_window": is_open_window,
            "trend_umbral": np.full(len(df), float(trend_umbral)),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura, trend_n, trend_umbral):
    ind = indicators(df, hora_cierre, hora_apertura, trend_n, trend_umbral)

    is_close_bar = ind["is_close_bar"] == 1.0
    is_open_window = ind["is_open_window"] == 1.0

    trend_ok = ind["pct_dist_sma"] >= trend_umbral
    trend_ok = trend_ok.fillna(False)

    entries = is_close_bar & trend_ok
    exits = is_open_window

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits