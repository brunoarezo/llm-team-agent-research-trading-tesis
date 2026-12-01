import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_breakout": (15, 90, "int"),
    "atr_mult_trail": (1.0, 5.0, "float"),
    "atr_len": (7, 40, "int"),
    "vol_mult": (0.5, 2.5, "float"),
    "max_hold": (15, 90, "int"),
}


def indicators(df, lookback_breakout, atr_mult_trail, atr_len, vol_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian excluyendo la barra actual (shift(1) antes del rolling)
    donchian_high = high.shift(1).rolling(window=lookback_breakout, min_periods=lookback_breakout).max()

    # Media móvil de volumen (20 barras) - no mira al futuro
    vol_ma20 = volume.rolling(window=20, min_periods=20).mean()
    vol_threshold = vol_ma20 * vol_mult

    # ATR clásico (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["vol_ma20"] = vol_ma20
    out["vol_threshold"] = vol_threshold
    out["atr"] = atr
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, lookback_breakout, atr_mult_trail, atr_len, vol_mult, max_hold):
    ind = indicators(df, lookback_breakout, atr_mult_trail, atr_len, vol_mult, max_hold)

    close = df["close"]
    volume = df["volume"]
    donchian_high = ind["donchian_high"]
    vol_threshold = ind["vol_threshold"]
    atr = ind["atr"]

    breakout_cond = (close > donchian_high) & (volume > vol_threshold)
    breakout_cond = breakout_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    breakout_vals = breakout_cond.values

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
            continue

        # Actualiza el máximo de cierres alcanzado desde la entrada (sin mirar al futuro)
        if close_vals[i] > running_max_close:
            running_max_close = close_vals[i]

        current_atr = atr_vals[i]
        trail_stop_hit = False
        if not np.isnan(current_atr):
            trail_level = running_max_close - atr_mult_trail * current_atr
            if close_vals[i] < trail_level:
                trail_stop_hit = True

        time_stop_hit = (i - entry_idx) >= max_hold

        if trail_stop_hit or time_stop_hit:
            exits.iloc[i] = True
            in_position = False
            entry_idx = -1
            running_max_close = -np.inf

    return entries, exits