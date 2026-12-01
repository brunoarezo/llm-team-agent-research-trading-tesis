import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "chan_len": (10, 130, "int"),
    "squeeze_q": (0.2, 0.85, "float"),
    "vol_mult": (0.8, 2.6, "float"),
    "hold_bars": (5, 65, "int"),
    "stop_atr": (0.8, 3.2, "float"),
}


def indicators(df, chan_len, squeeze_q, vol_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal previo (excluye la barra actual)
    chan_high = high.shift(1).rolling(chan_len).max()
    chan_width = (high - low).shift(1).rolling(chan_len).max() - (high - low).shift(1).rolling(chan_len).min()
    # amplitud del canal = max(high[chan]) - min(low[chan]), usando ventanas desplazadas
    roll_high_prev = high.shift(1).rolling(chan_len).max()
    roll_low_prev = low.shift(1).rolling(chan_len).min()
    chan_amplitude = roll_high_prev - roll_low_prev

    # Cuantil de amplitudes de canal sobre los últimos 180 periodos (usando solo info pasada)
    squeeze_threshold = chan_amplitude.rolling(180).quantile(squeeze_q)

    # Mediana de volumen de las chan_len barras previas (excluida la actual)
    vol_median_prev = volume.shift(1).rolling(chan_len).median()
    vol_ratio = volume / vol_median_prev

    # ATR(20) clásico
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    out = pd.DataFrame(
        {
            "chan_high": chan_high,
            "chan_amplitude": chan_amplitude,
            "squeeze_threshold": squeeze_threshold,
            "vol_ratio": vol_ratio,
            "atr20": atr20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, chan_len, squeeze_q, vol_mult, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, chan_len, squeeze_q, vol_mult, hold_bars, stop_atr)

    chan_high = ind["chan_high"]
    chan_amplitude = ind["chan_amplitude"]
    squeeze_threshold = ind["squeeze_threshold"]
    vol_ratio = ind["vol_ratio"]
    atr20 = ind["atr20"]

    breakout = close > chan_high
    was_squeezed = chan_amplitude < squeeze_threshold
    volume_expansion = vol_ratio > vol_mult

    valid = chan_high.notna() & squeeze_threshold.notna() & vol_ratio.notna()

    entries = (breakout & was_squeezed & volume_expansion & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    bars_held = 0
    highest_since_entry = -np.inf
    broken_chan_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr20.to_numpy()
    chan_high_arr = chan_high.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > highest_since_entry:
                highest_since_entry = close_arr[i]

            atr_val = atr_arr[i]
            trail_stop = (
                highest_since_entry - stop_atr * atr_val
                if not np.isnan(atr_val)
                else -np.inf
            )

            hit_hold_cap = bars_held >= hold_bars
            hit_trail_stop = close_arr[i] < trail_stop
            hit_chan_fail = close_arr[i] < broken_chan_high

            if hit_hold_cap or hit_trail_stop or hit_chan_fail:
                exits_arr[i] = True
                in_position = False
                entry_idx = None
                bars_held = 0
                highest_since_entry = -np.inf
                broken_chan_high = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            bars_held = 0
            highest_since_entry = close_arr[i]
            broken_chan_high = chan_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits