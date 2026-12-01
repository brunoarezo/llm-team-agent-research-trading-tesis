import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_ma_n": (20, 80, "int"),
    "exit_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, vol_mult, vol_ma_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Máximo de los closes de las últimas donchian_n barras cerradas,
    # excluyendo la barra actual: shift(1) antes del rolling.
    donchian_high = close.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    # Mínimo de los closes de las últimas exit_n barras cerradas (trailing de salida).
    exit_low = close.shift(1).rolling(exit_n, min_periods=exit_n).min()

    # Media móvil de volumen evaluada hasta t-1 (sin la barra actual).
    vol_ma = volume.shift(1).rolling(vol_ma_n, min_periods=vol_ma_n).mean()

    # Marca de ruptura en la barra t: close[t] > H[t]
    breakout = close > donchian_high

    # Actividad de tics/volumen superior a lo normal en la barra de ruptura.
    vol_spike = volume > (vol_mult * vol_ma)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["vol_ma"] = vol_ma
    out["breakout"] = breakout.astype(float)
    out["vol_spike"] = vol_spike.astype(float)
    return out


def generate_signals(df, donchian_n, vol_mult, vol_ma_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    donchian_high = close.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    exit_low = close.shift(1).rolling(exit_n, min_periods=exit_n).min()
    vol_ma = volume.shift(1).rolling(vol_ma_n, min_periods=vol_ma_n).mean()

    breakout = close > donchian_high
    vol_spike_on_breakout = volume > (vol_mult * vol_ma)

    # La confirmación se evalúa en la barra t+1: ruptura ocurrida en t (barra previa),
    # cierre de t+1 por encima del cierre de t, y el pico de volumen fue en t.
    breakout_prev = breakout.shift(1).fillna(False).astype(bool)
    vol_spike_prev = vol_spike_on_breakout.shift(1).fillna(False).astype(bool)
    close_confirms = close > close.shift(1)

    entries = (breakout_prev & vol_spike_prev & close_confirms).fillna(False)
    entries = entries.to_numpy()

    exit_signal = (close < exit_low).fillna(False).to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_signal[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries_series = pd.Series(entries_out, index=df.index)
    exits_series = pd.Series(exits_out, index=df.index)
    return entries_series, exits_series