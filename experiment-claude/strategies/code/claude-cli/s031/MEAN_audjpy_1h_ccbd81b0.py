import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (20, 80, "int"),          # ventana SMA/STD para el z-score, centrado en 48
    "z_entry": (1.0, 3.5, "float"),  # umbral de sobreextensión para entrar, centrado en 2.0
    "z_exit": (-1.0, 0.5, "float"),  # umbral de retorno a la media para salir, centrado en -0.2
    "atr_period": (10, 40, "int"),   # ventana del ATR, centrado en 24
    "max_hold": (10, 48, "int"),     # barras máximas en la posición, centrado en 24
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n, z_entry, z_exit, atr_period, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    std_safe = std.replace(0.0, np.nan)
    z = (close - sma) / std_safe

    tr = _true_range(high, low, close)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    prev_bar_range = (high - low).shift(1)

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "z": z,
            "atr": atr,
            "atr_prev": atr_prev,
            "prev_bar_range": prev_bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, z_entry, z_exit, atr_period, max_hold):
    ind = indicators(df, n, z_entry, z_exit, atr_period, max_hold)

    close = df["close"].to_numpy(dtype=float, copy=True)
    open_ = df["open"].to_numpy(dtype=float, copy=True)
    low = df["low"].to_numpy(dtype=float, copy=True)

    z = ind["z"].to_numpy(dtype=float, copy=True)
    atr = ind["atr"].to_numpy(dtype=float, copy=True)
    atr_prev = ind["atr_prev"].to_numpy(dtype=float, copy=True)
    prev_bar_range = ind["prev_bar_range"].to_numpy(dtype=float, copy=True)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    range_mult = 1.5
    stop_mult = 1.0

    in_position = False
    entry_low = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n_bars):
        if not in_position:
            cond_stretch = z[i] < -z_entry
            cond_stabilize = close[i] > open_[i]
            cond_prev_range = prev_bar_range[i] > range_mult * atr_prev[i]

            if cond_stretch and cond_stabilize and cond_prev_range:
                entries[i] = True
                in_position = True
                entry_low = low[i]
                entry_atr = atr_prev[i]
                bars_held = 0
        else:
            bars_held += 1

            cond_reversion = z[i] >= z_exit
            cond_timeout = bars_held >= max_hold
            cond_stop = close[i] < (entry_low - stop_mult * entry_atr)

            if cond_reversion or cond_timeout or cond_stop:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                entry_atr = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits