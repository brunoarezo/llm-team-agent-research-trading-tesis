import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "mult": (1.0, 3.0, "float"),
    "vol_n": (10, 40, "int"),
    "sma_largo": (50, 300, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, mult, vol_n, sma_largo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    # ATR calculado sobre barras anteriores a la actual (shift(1))
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    rng = high - low
    close_frac = (close - low) / rng.replace(0, np.nan)
    bar_return = close / open_ - 1.0

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)

    sma_long = close.rolling(sma_largo, min_periods=sma_largo).mean()
    close_avg_target = close.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range"] = rng
    out["range_ratio"] = rng / atr
    out["close_frac"] = close_frac
    out["bar_return"] = bar_return
    out["volume_avg"] = vol_avg
    out["sma_long"] = sma_long
    out["close_avg_target"] = close_avg_target
    return out


def generate_signals(df, atr_n, mult, vol_n, sma_largo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    rng = high - low
    close_frac = (close - low) / rng.replace(0, np.nan)
    bar_return = close / open_ - 1.0

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)

    sma_long = close.rolling(sma_largo, min_periods=sma_largo).mean()
    close_avg_target = close.rolling(atr_n, min_periods=atr_n).mean()

    cond_range = rng > (mult * atr)
    cond_close = (close_frac > 0.35) & (bar_return < 0)
    cond_vol = volume < vol_avg
    cond_regime = close > sma_long

    raw_entry = (cond_range & cond_close & cond_vol & cond_regime).fillna(False)
    raw_exit_target = (close > close_avg_target).fillna(False)

    # Señal decidida con la barra ya cerrada -> ejecutada en la apertura
    # de la barra siguiente.
    entry_signal = raw_entry.shift(1).fillna(False)
    exit_target_signal = raw_exit_target.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_signal.values
    exit_target_vals = exit_target_signal.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_target_vals[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits