import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window": (5, 30, "int"),
    "r": (1.0, 3.0, "float"),
    "v": (0.3, 1.5, "float"),
    "pos_thresh": (0.15, 0.5, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, window, r, v, pos_thresh, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low

    # Promedios calculados SOLO con barras previas (excluyen la barra actual)
    # para evitar que la propia barra de señal infle su referencia.
    avg_range = rango.shift(1).rolling(window=window, min_periods=window).mean()
    avg_volume = volume.shift(1).rolling(window=window, min_periods=window).mean()

    close_pos = (close - low) / (high - low).replace(0, np.nan)
    bearish = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "rango": rango,
            "avg_range": avg_range,
            "volume": volume,
            "avg_volume": avg_volume,
            "close_pos": close_pos,
            "bearish": bearish,
        },
        index=df.index,
    )
    return out


def generate_signals(df, window, r, v, pos_thresh, hold_bars):
    ind = indicators(df, window, r, v, pos_thresh, hold_bars)

    open_ = df["open"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    rango = ind["rango"]
    avg_range = ind["avg_range"]
    avg_volume = ind["avg_volume"]
    close_pos = ind["close_pos"]

    cond_a = (close < open_) & (rango > r * avg_range)
    cond_b = volume < v * avg_volume
    cond_c = close_pos < pos_thresh

    signal = (cond_a & cond_b & cond_c).fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal.
    entry_signal = signal.shift(1).fillna(False)
    # High de la barra que generó la señal (misma barra que "signal"),
    # alineado con la barra de entrada.
    signal_high = high.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal_vals = entry_signal.values
    signal_high_vals = signal_high.values
    close_vals = close.values

    in_position = False
    bars_in_trade = 0
    exit_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                in_position = True
                bars_in_trade = 0
                exit_level = signal_high_vals[i]
                entries.iloc[i] = True
        else:
            bars_in_trade += 1
            close_above = (not np.isnan(exit_level)) and (close_vals[i] > exit_level)
            if close_above or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                exit_level = np.nan

    return entries, exits