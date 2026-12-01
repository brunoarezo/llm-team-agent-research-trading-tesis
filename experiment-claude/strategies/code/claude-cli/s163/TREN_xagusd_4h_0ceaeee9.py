import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (20, 80, "int"),
    "n_atr": (7, 30, "int"),
    "vol_pct": (0.3, 0.8, "float"),
    "trail_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_fast, n_slow, n_atr, vol_pct, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=n_fast, adjust=False, min_periods=n_fast).mean()
    ema_slow = close.ewm(span=n_slow, adjust=False, min_periods=n_slow).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    atr_norm = atr / close

    window = 250
    vol_threshold = atr_norm.rolling(window=window, min_periods=window).quantile(vol_pct)

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, n_fast, n_slow, n_atr, vol_pct, trail_atr):
    ind = indicators(df, n_fast, n_slow, n_atr, vol_pct, trail_atr)

    close = df["close"]
    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    atr = ind["atr"]
    atr_norm = ind["atr_norm"]
    vol_threshold = ind["vol_threshold"]

    cond = (ema_fast > ema_slow) & (close > ema_slow) & (atr_norm < vol_threshold)
    cond = cond.fillna(False)
    # la señal se confirma con la barra cerrada; se actúa en la barra siguiente
    cond_shifted = cond.shift(1, fill_value=False)

    n = len(df)
    close_arr = close.values
    ema_fast_arr = ema_fast.values
    ema_slow_arr = ema_slow.values
    atr_arr = atr.values
    cond_shifted_arr = cond_shifted.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    position = False
    running_max = np.nan

    for i in range(n):
        if position:
            if np.isnan(running_max) or close_arr[i] > running_max:
                running_max = close_arr[i]

            atr_i = atr_arr[i]
            stop_hit = False
            if not np.isnan(atr_i):
                stop_level = running_max - trail_atr * atr_i
                if close_arr[i] < stop_level:
                    stop_hit = True

            cruce_bajista = ema_fast_arr[i] < ema_slow_arr[i]

            if stop_hit or cruce_bajista:
                exits_arr[i] = True
                position = False
                running_max = np.nan
                continue

        if (not position) and cond_shifted_arr[i]:
            entries_arr[i] = True
            position = True
            running_max = close_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits