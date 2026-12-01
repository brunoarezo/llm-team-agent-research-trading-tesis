import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "ma_slow": (30, 150, "int"),
    "slope_n": (5, 60, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df, entry_n, exit_n, ma_slow, slope_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian superior/inferior calculado SOLO con barras pasadas
    # (shift(1) excluye la barra actual del cálculo del rolling max/min).
    donchian_upper_prev = high.rolling(entry_n).max().shift(1)
    donchian_lower_prev = low.rolling(exit_n).min().shift(1)

    # Media larga y su pendiente sobre slope_n barras, causal (sin center=True).
    sma_slow = close.rolling(ma_slow).mean()
    sma_slow_lag = sma_slow.shift(slope_n)
    slope = sma_slow - sma_slow_lag

    breakout_up = (close > donchian_upper_prev).astype(float)
    slope_positive = (slope > 0).astype(float)
    channel_exit = (close < donchian_lower_prev).astype(float)

    out = pd.DataFrame(
        {
            "donchian_upper_prev": donchian_upper_prev,
            "donchian_lower_prev": donchian_lower_prev,
            "sma_slow": sma_slow,
            "sma_slow_lag": sma_slow_lag,
            "slope": slope,
            "breakout_up": breakout_up,
            "slope_positive": slope_positive,
            "channel_exit": channel_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_n, exit_n, ma_slow, slope_n, hold_max):
    ind = indicators(df, entry_n, exit_n, ma_slow, slope_n, hold_max)

    raw_entry = ((ind["breakout_up"] > 0) & (ind["slope_positive"] > 0)).fillna(False)
    raw_channel_exit = (ind["channel_exit"] > 0).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_channel_exit.to_numpy()

    in_position = False
    bars_held = 0

    # Bucle secuencial (causal): en cada barra solo se usan datos de esa
    # barra o anteriores. Se necesita estado explícito para poder aplicar
    # la salida por tiempo máximo (hold_max), que depende de cuántas barras
    # lleva abierta la posición.
    for i in range(n):
        if in_position:
            bars_held += 1
            forced_exit = bars_held >= hold_max
            if raw_exit_arr[i] or forced_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
        if (not in_position) and raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits