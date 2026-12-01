import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (20, 120, "int"),
    "pullback_n": (5, 30, "int"),
    "min_above_bars": (2, 10, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, trend_n, pullback_n, min_above_bars, hold_bars):
    close = df["close"]

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()
    pullback_sma = close.rolling(pullback_n, min_periods=pullback_n).mean()

    dist_to_trend = close - trend_sma
    dist_to_pullback = close - pullback_sma

    was_above_pullback = (
        close.shift(min_above_bars) > pullback_sma.shift(min_above_bars)
    ).astype(float)

    out = pd.DataFrame(
        {
            "trend_sma": trend_sma,
            "pullback_sma": pullback_sma,
            "dist_to_trend": dist_to_trend,
            "dist_to_pullback": dist_to_pullback,
            "was_above_pullback": was_above_pullback,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, pullback_n, min_above_bars, hold_bars):
    close = df["close"]
    ind = indicators(df, trend_n, pullback_n, min_above_bars, hold_bars)
    trend_sma = ind["trend_sma"]
    pullback_sma = ind["pullback_sma"]

    # Regimen alcista confirmado con el cierre de la barra anterior.
    uptrend_regime = close.shift(1) > trend_sma.shift(1)

    # El precio estuvo por encima de la media corta hace >= min_above_bars barras
    # (la tendencia de corto plazo era alcista antes del retroceso).
    was_above_before = close.shift(min_above_bars) > pullback_sma.shift(min_above_bars)

    # En la barra previa el cierre estaba por debajo (o igual) de la media corta:
    # eso es el retroceso.
    was_below_prev = close.shift(1) < pullback_sma.shift(1)

    # Ahora el cierre vuelve a tocar/cruzar por encima de la media corta.
    crosses_up_or_touches = (close >= pullback_sma) & was_below_prev

    raw_entries = uptrend_regime & was_above_before & crosses_up_or_touches
    raw_entries = raw_entries.fillna(False)

    regime_break = (close < trend_sma).fillna(False)

    n = len(df)
    entries_arr = raw_entries.to_numpy().copy()
    regime_break_arr = regime_break.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if regime_break_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            else:
                # Ya estamos dentro: no generamos una señal de entrada adicional.
                entries_arr[i] = False
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits