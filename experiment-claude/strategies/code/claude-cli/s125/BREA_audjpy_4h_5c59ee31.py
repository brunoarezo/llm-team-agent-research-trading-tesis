import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 150, "int"),
    "trend_n": (50, 300, "int"),
    "exit_n": (3, 25, "int"),
    "max_hold": (10, 150, "int"),
}


def indicators(df, don_n, trend_n, exit_n, max_hold):
    high = df["high"]
    close = df["close"]

    # Techo del canal de ruptura: máximo de las don_n barras ANTERIORES,
    # excluyendo la barra en curso (shift(1) tras el rolling).
    donchian_high = high.rolling(don_n).max().shift(1)

    # Filtro de tendencia de fondo (más lento que el canal de ruptura).
    sma_trend = close.rolling(trend_n).mean()

    # Media rápida usada como gatillo de salida (exit_n << don_n).
    sma_exit = close.rolling(exit_n).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "sma_trend": sma_trend,
            "sma_exit": sma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, trend_n, exit_n, max_hold):
    ind = indicators(df, don_n, trend_n, exit_n, max_hold)

    close = df["close"]
    donchian_high = ind["donchian_high"]
    sma_trend = ind["sma_trend"]
    sma_exit = ind["sma_exit"]

    prev_close = close.shift(1)
    prev_bl = donchian_high.shift(1)

    # Cruce al alza del canal, con la ruptura a favor de la tendencia de fondo.
    raw_entry = (
        (close > donchian_high)
        & (prev_close <= prev_bl)
        & (close > sma_trend)
    )
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_exit_vals = sma_exit.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    n = len(df)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            fast_val = sma_exit_vals[i]
            below_fast = (not np.isnan(fast_val)) and (close_vals[i] < fast_val)
            time_exit = bars_held >= max_hold
            if below_fast or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits