import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_len": (15, 100, "int"),
    "vol_mult": (0.8, 2.0, "float"),
    "atr_mult": (1.5, 4.0, "float"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, break_len, vol_mult, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de las break_len barras previas (sin incluir la barra actual)
    prior_high = high.shift(1).rolling(window=break_len, min_periods=break_len).max()

    # Media de volumen de 50 barras (sin incluir la barra actual)
    vol_avg = volume.shift(1).rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_avg

    # ATR(14) clásico
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["breakout"] = close > prior_high
    out["vol_ok"] = vol_ratio >= vol_mult
    return out


def generate_signals(df, break_len, vol_mult, atr_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    prior_high = high.shift(1).rolling(window=break_len, min_periods=break_len).max()
    vol_avg = volume.shift(1).rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_avg

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()

    entry_signal = (close > prior_high) & (vol_ratio >= vol_mult)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entry_sig_vals = entry_signal.to_numpy()

    in_position = False
    entry_idx = 0
    running_max_close = -np.inf
    bars_since_new_high = 0

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i] and not np.isnan(atr_vals[i]):
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
                bars_since_new_high = 0
                entries.iloc[i] = True
        else:
            # Actualizar el máximo de cierre alcanzado desde la entrada
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]
                bars_since_new_high = 0
            else:
                bars_since_new_high += 1

            cur_atr = atr_vals[i]
            trail_stop_hit = (
                not np.isnan(cur_atr)
                and close_vals[i] < running_max_close - atr_mult * cur_atr
            )
            time_stop_hit = bars_since_new_high >= max_hold

            if trail_stop_hit or time_stop_hit:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf
                bars_since_new_high = 0

    return entries, exits