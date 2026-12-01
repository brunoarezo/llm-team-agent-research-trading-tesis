import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (8, 40, "int"),
    "n_slow": (40, 150, "int"),
    "d": (0.2, 1.2, "float"),
    "t": (1.0, 4.5, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def indicators(df, n_fast, n_slow, d, t):
    close = df["close"]

    sma_fast = close.rolling(window=n_fast, min_periods=n_fast).mean()
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()
    atr = _atr(df, 14)

    band_upper = sma_fast + d * atr

    hour = df.index.hour
    not_midnight = pd.Series(hour != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["band_upper"] = band_upper
    out["trend_up"] = (sma_fast > sma_slow).astype(float)
    out["above_slow"] = (close > sma_slow).astype(float)
    out["not_extended"] = (close <= band_upper).astype(float)
    out["not_midnight"] = not_midnight.astype(float)
    out["t_param"] = t

    return out


def generate_signals(df, n_fast, n_slow, d, t):
    close = df["close"]
    ind = indicators(df, n_fast, n_slow, d, t)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    atr = ind["atr"]

    valid = sma_fast.notna() & sma_slow.notna() & atr.notna()

    hour = df.index.hour
    not_midnight = hour != 0

    entry_cond = (
        not_midnight
        & (close > sma_slow)
        & (sma_fast > sma_slow)
        & (close <= sma_fast + d * atr)
        & valid
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_slow_vals = sma_slow.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values
    not_midnight_vals = not_midnight

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf
    max_hold_bars = 60

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx

            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            trail_hit = False
            below_slow = False
            time_hit = False

            if not np.isnan(atr_vals[i]):
                trail_hit = close_vals[i] < (running_max_close - t * atr_vals[i])

            if not np.isnan(sma_slow_vals[i]):
                below_slow = close_vals[i] < sma_slow_vals[i]

            if bars_held >= max_hold_bars:
                time_hit = True

            exit_signal = trail_hit or below_slow or time_hit

            if exit_signal:
                if not_midnight_vals[i]:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    running_max_close = -np.inf
                # si es barra 00:00, se pospone: no se marca salida, sigue en posicion
            continue

        if not in_position and entry_cond_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            running_max_close = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits