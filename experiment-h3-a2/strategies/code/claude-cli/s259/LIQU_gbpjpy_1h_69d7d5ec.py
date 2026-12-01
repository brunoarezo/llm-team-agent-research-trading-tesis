import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 15, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "spike_mult": (1.2, 4.0, "float"),
    "hold_max": (4, 48, "int"),
}

_STOP_ATR = 1.0           # fijo: distancia de stop en múltiplos de ATR bajo el mínimo de entrada
_BASELINE_LOOKBACK = 20   # fijo: barras previas a la ventana de caída usadas como actividad "normal"
_BRAKE_FRAC = 0.25        # fijo: fracción del rango de la barra que exige el freno de precio


def indicators(df, drop_bars, drop_atr, atr_n, spike_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Caída material: referencia de cierre k barras atrás y umbral en múltiplos de ATR
    close_ref = close.shift(drop_bars)
    drop_thresh = close_ref - drop_atr * atr
    drop_margin = close - drop_thresh  # negativo => caída suficiente

    # Pico de liquidación: máximo de volumen de tics en las últimas drop_bars barras
    # frente a la media de actividad de las _BASELINE_LOOKBACK barras previas a esa ventana
    recent_max_vol = volume.rolling(drop_bars, min_periods=drop_bars).max()
    baseline_vol = (
        volume.shift(drop_bars)
        .rolling(_BASELINE_LOOKBACK, min_periods=_BASELINE_LOOKBACK)
        .mean()
    )
    spike_ratio = recent_max_vol / baseline_vol

    # Agotamiento: el volumen de la barra actual queda por debajo del pico reciente
    exhaustion_margin = recent_max_vol - volume  # positivo => ya no ejecuta al mismo ritmo

    # Freno de precio: la barra no cierra en su extremo inferior
    bar_range = (high - low).replace(0.0, np.nan)
    brake_level = low + _BRAKE_FRAC * bar_range
    brake_margin = close - brake_level  # positivo => freno cumplido

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_ref"] = close_ref
    out["drop_thresh"] = drop_thresh
    out["drop_margin"] = drop_margin
    out["recent_max_vol"] = recent_max_vol
    out["baseline_vol"] = baseline_vol
    out["spike_ratio"] = spike_ratio
    out["exhaustion_margin"] = exhaustion_margin
    out["brake_level"] = brake_level
    out["brake_margin"] = brake_margin
    return out


def generate_signals(df, drop_bars, drop_atr, atr_n, spike_mult, hold_max):
    ind = indicators(df, drop_bars, drop_atr, atr_n, spike_mult, hold_max)

    close = df["close"].values
    low = df["low"].values
    atr = ind["atr"].values
    close_ref = ind["close_ref"].values
    drop_thresh = ind["drop_thresh"].values
    spike_ratio = ind["spike_ratio"].values
    exhaustion_margin = ind["exhaustion_margin"].values
    brake_margin = ind["brake_margin"].values

    n = len(df)
    raw_entry = (
        (close < drop_thresh)
        & (spike_ratio > spike_mult)
        & (exhaustion_margin > 0.0)
        & (brake_margin > 0.0)
        & ~np.isnan(drop_thresh)
        & ~np.isnan(spike_ratio)
        & ~np.isnan(atr)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target = np.nan
    stop_level = np.nan
    entry_bar = -1

    for t in range(n):
        if not in_position:
            if raw_entry[t]:
                entries[t] = True
                in_position = True
                target = close_ref[t]
                stop_level = low[t] - _STOP_ATR * atr[t]
                entry_bar = t
        else:
            bars_held = t - entry_bar
            if close[t] > target or close[t] < stop_level or bars_held >= hold_max:
                exits[t] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s