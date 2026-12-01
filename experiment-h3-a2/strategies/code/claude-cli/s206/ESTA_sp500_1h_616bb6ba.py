import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hour_target": (0, 23, "int"),
    "q_vol": (0.4, 1.0, "float"),
    "n_hist": (10, 60, "int"),
    "n_trend": (10, 100, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hour_target, q_vol, n_hist, n_trend, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    hour_series = pd.Series(hour, index=df.index)

    # Media histórica del volumen de tics para esa misma hora del día,
    # calculada solo con ocurrencias PASADAS de esa hora (shift(1) excluye
    # la barra actual, rolling usa las n_hist barras previas de esa hora).
    hist_avg_vol = volume.groupby(hour_series).transform(
        lambda s: s.shift(1).rolling(window=n_hist, min_periods=n_hist).mean()
    )

    vol_ratio = volume / hist_avg_vol

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour_series
    out["tick_vol_hist_avg"] = hist_avg_vol
    out["tick_vol_ratio"] = vol_ratio
    out["sma_trend"] = sma_trend
    out["close_above_sma"] = close > sma_trend
    return out


def generate_signals(df, hour_target, q_vol, n_hist, n_trend, hold_bars):
    ind = indicators(df, hour_target, q_vol, n_hist, n_trend, hold_bars)

    is_target_hour = ind["hour"] == hour_target
    low_activity = ind["tick_vol_ratio"] < q_vol
    trend_ok = ind["close_above_sma"]

    valid = ind["tick_vol_hist_avg"].notna() & ind["sma_trend"].notna()

    entries = (is_target_hour & low_activity & trend_ok & valid).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits