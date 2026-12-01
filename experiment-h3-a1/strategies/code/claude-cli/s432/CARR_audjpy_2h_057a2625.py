import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_len": (40, 240, "int"),
    "vol_window": (10, 80, "int"),
    "vol_pct": (20, 85, "int"),
    "hold_bars": (10, 150, "int"),
}


def indicators(df, trend_len, vol_window, vol_pct, hold_bars):
    close = df["close"]

    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_window, min_periods=vol_window).std()

    # Todo lo que decide la barra t se calcula con información cerrada
    # hasta t-1: desplazamos la volatilidad realizada un periodo antes de
    # construir su percentil móvil, así el umbral nunca usa la barra actual.
    vol_lagged = realized_vol.shift(1)

    min_periods_pct = max(vol_window * 2, 50)
    vol_threshold = vol_lagged.rolling(500, min_periods=min_periods_pct).quantile(
        vol_pct / 100.0
    )

    close_lag = close.shift(1)
    sma_lag = sma.shift(1)

    out = pd.DataFrame(
        {
            "sma": sma,
            "close_lag": close_lag,
            "sma_lag": sma_lag,
            "realized_vol": realized_vol,
            "vol_lagged": vol_lagged,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, vol_window, vol_pct, hold_bars):
    ind = indicators(df, trend_len, vol_window, vol_pct, hold_bars)

    trend_up = ind["close_lag"] > ind["sma_lag"]
    trend_down = ind["close_lag"] < ind["sma_lag"]
    vol_low = ind["vol_lagged"] < ind["vol_threshold"]
    vol_high = ind["vol_lagged"] > ind["vol_threshold"]

    valid = (
        ind["sma_lag"].notna()
        & ind["close_lag"].notna()
        & ind["vol_lagged"].notna()
        & ind["vol_threshold"].notna()
    )

    entry_condition = (trend_up & vol_low & valid).fillna(False).to_numpy()
    exit_condition_flags = (trend_down | vol_high).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_condition_flags[i] or bars_held >= hold_bars:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits