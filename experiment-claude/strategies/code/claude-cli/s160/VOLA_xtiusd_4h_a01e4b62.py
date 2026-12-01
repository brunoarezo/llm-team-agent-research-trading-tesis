import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "salida_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, rango_n, atr_mult, vol_mult, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR "hasta la barra anterior": la ventana no incluye la barra actual.
    atr = true_range.rolling(rango_n).mean().shift(1)

    # Media de volumen de 20 barras, también hasta la barra anterior.
    vol_ma = volume.rolling(20).mean().shift(1)

    # Canal Donchian superior (entrada) e inferior (salida), ambos desplazados
    # una barra para excluir la barra actual del cálculo del rango previo.
    donchian_upper = high.rolling(rango_n).max().shift(1)
    donchian_lower_exit = low.rolling(salida_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_threshold"] = atr_mult * atr
    out["vol_ma"] = vol_ma
    out["vol_threshold"] = vol_mult * vol_ma
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_exit"] = donchian_lower_exit
    return out


def generate_signals(df, rango_n, atr_mult, vol_mult, salida_n, hold_max):
    ind = indicators(df, rango_n, atr_mult, vol_mult, salida_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["donchian_upper"]
    range_expansion = ind["true_range"] > ind["atr_threshold"]
    volume_expansion = volume > ind["vol_threshold"]

    raw_entry = (breakout & range_expansion & volume_expansion).fillna(False)
    exit_channel = (close < ind["donchian_lower_exit"]).fillna(False)

    raw_entry_vals = raw_entry.to_numpy()
    exit_channel_vals = exit_channel.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_channel_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )