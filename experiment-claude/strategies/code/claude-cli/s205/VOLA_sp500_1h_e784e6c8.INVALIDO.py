import pandas as pd
import numpy as np

PARAM_SPACE = {
    "shock_k": (1.0, 4.0, "float"),
    "vol_n": (10, 60, "int"),
    "trend_n": (50, 300, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, shock_k, vol_n, trend_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno horario y su volatilidad reciente (sin incluir la barra actual)
    r = close.pct_change()
    sigma = r.rolling(vol_n).std().shift(1)
    shock_threshold = -shock_k * sigma

    # Posicion del cierre dentro del rango de la propia barra (0 = minimo, 1 = maximo)
    bar_range = (high - low).replace(0.0, np.nan)
    range_position = (close - low) / bar_range

    # Filtro de tendencia larga
    sma_trend = close.rolling(trend_n).mean()
    dist_to_trend = close - sma_trend

    shock = r <= shock_threshold
    recovery = range_position > 0.5
    trend_ok = close > sma_trend

    signal = shock & recovery & trend_ok

    out = pd.DataFrame(
        {
            "r": r,
            "sigma": sigma,
            "shock_threshold": shock_threshold,
            "range_position": range_position,
            "sma_trend": sma_trend,
            "dist_to_trend": dist_to_trend,
            "shock": shock,
            "recovery": recovery,
            "trend_ok": trend_ok,
            "signal": signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, shock_k, vol_n, trend_n, hold_bars):
    ind = indicators(df, shock_k, vol_n, trend_n, hold_bars)
    signal = ind["signal"].fillna(False).values

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close[i] > entry_high:
                exit_now = True
            elif close[i] < entry_low:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_held = 0
        else:
            if signal[i]:
                entries.iat[i] = True
                in_position = True
                entry_high = high[i]
                entry_low = low[i]
                bars_held = 0

    return entries, exits