import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 80, "int"),
    "k": (3, 25, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "hold_max": (6, 30, "int"),
}


def indicators(df, n, k, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_n = close.rolling(window=n, min_periods=n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(window=50, min_periods=50).mean()

    below = (close < sma_n).astype(float)
    # cuantas barras consecutivas inmediatamente anteriores a t estuvieron
    # por debajo de su propia SMA(n) contemporanea (sin incluir t)
    below_prev = below.shift(1)
    consec_below_prior = below_prev.rolling(window=k, min_periods=k).sum()

    out = pd.DataFrame(index=df.index)
    out["sma_n"] = sma_n
    out["true_range"] = tr
    out["atr50"] = atr50
    out["below"] = below
    out["consec_below_prior"] = consec_below_prior
    out["hour"] = df.index.hour
    return out


def generate_signals(df, n, k, stop_atr, hold_max):
    ind = indicators(df, n, k, stop_atr, hold_max)

    close = df["close"].to_numpy()
    sma_n = ind["sma_n"].to_numpy()
    atr50 = ind["atr50"].to_numpy()
    hour = ind["hour"].to_numpy()
    consec_below_prior = ind["consec_below_prior"].to_numpy()

    n_bars = len(df)

    valid = ~(np.isnan(sma_n) | np.isnan(atr50) | np.isnan(consec_below_prior))
    not_mid = hour != 0
    cross_fresh = (close > sma_n) & (consec_below_prior >= k)

    entries_raw = valid & not_mid & cross_fresh

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1
    max_close = -np.inf
    entry_atr = np.nan

    for t in range(n_bars):
        if not in_position:
            if entries_raw[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                max_close = close[t]
                entry_atr = atr50[t]
        else:
            if close[t] > max_close:
                max_close = close[t]

            if not_mid[t] and not np.isnan(sma_n[t]) and not np.isnan(entry_atr):
                cond_a = close[t] < sma_n[t]
                cond_b = close[t] < (max_close - stop_atr * entry_atr)
                cond_c = (t - entry_idx) >= hold_max

                if cond_a or cond_b or cond_c:
                    exits[t] = True
                    in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits