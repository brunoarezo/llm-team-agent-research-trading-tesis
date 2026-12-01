import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),   # hora (UTC) de la barra que coincide con el cierre americano
    "sma_n": (20, 120, "int"),        # ventana de la media larga (filtro de tendencia)
    "hold_bars": (2, 12, "int"),      # barras de 2h a mantener la posición (overnight -> reapertura asiática)
    "stop_atr": (1.0, 4.0, "float"),  # múltiplo de ATR(14) desde el precio de entrada para el stop
}


def indicators(df, hora_cierre, sma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_hour = hour == hora_cierre

    trend_up = close > sma

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "hour": hour,
            "is_close_hour": is_close_hour,
            "trend_up": trend_up,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, sma_n, hold_bars, stop_atr):
    ind = indicators(df, hora_cierre, sma_n, hold_bars, stop_atr)

    raw_entry = (
        ind["is_close_hour"]
        & ind["trend_up"]
        & ind["sma"].notna()
        & ind["atr"].notna()
    )

    n = len(df)
    close_vals = df["close"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = close_vals[i] < stop_level
            time_exit = bars_in_trade >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = -np.inf
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                stop_level = close_vals[i] - stop_atr * atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits