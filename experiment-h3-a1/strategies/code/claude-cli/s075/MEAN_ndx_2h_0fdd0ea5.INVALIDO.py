import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 300, "int"),
    "dip_lookback": (5, 40, "int"),
    "dip_pct": (0.02, 0.15, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_len, dip_lookback, dip_pct, hold_max):
    close = df["close"]
    high = df["high"]

    # Media móvil larga: define la tendencia estructural (solo datos pasados/actuales)
    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()

    # Máximo móvil de "high" sobre la ventana de retroceso (ventana trailing,
    # incluye la barra actual ya cerrada, nunca barras futuras)
    roll_high = high.rolling(dip_lookback, min_periods=dip_lookback).max()

    # Umbral de retroceso: nivel al que debe caer el close para considerarse "dip"
    dip_threshold = (1.0 - dip_pct) * roll_high

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "roll_high": roll_high,
            "dip_threshold": dip_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, dip_lookback, dip_pct, hold_max):
    ind = indicators(df, trend_len, dip_lookback, dip_pct, hold_max)

    close = df["close"].to_numpy()
    trend_ma = ind["trend_ma"].to_numpy()
    roll_high = ind["roll_high"].to_numpy()
    dip_threshold = ind["dip_threshold"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    target = np.nan  # máximo previo al retroceso, fijado en el momento de entrar

    for i in range(n):
        if np.isnan(trend_ma[i]) or np.isnan(roll_high[i]) or np.isnan(dip_threshold[i]):
            continue

        if not in_position:
            uptrend = close[i] > trend_ma[i]
            dip = close[i] <= dip_threshold[i]
            if uptrend and dip:
                entries[i] = True
                in_position = True
                entry_bar = i
                target = roll_high[i]
        else:
            bars_held = i - entry_bar
            recovered = close[i] >= target
            timed_out = bars_held >= hold_max
            trend_broken = close[i] < trend_ma[i]
            if recovered or timed_out or trend_broken:
                exits[i] = True
                in_position = False
                entry_bar = -1
                target = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits