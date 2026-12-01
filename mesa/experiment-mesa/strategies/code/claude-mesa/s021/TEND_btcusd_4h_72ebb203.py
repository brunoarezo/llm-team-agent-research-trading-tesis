import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "t_thr": (1.0, 4.0, "float"),
    "e": (2.0, 4.0, "float"),
    "atr_n": (14, 28, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()
    return atr


def indicators(df, n, t_thr, e, atr_n):
    close = df["close"]

    mom = close / close.shift(n) - 1.0
    atr = _atr(df, atr_n)
    escala = atr / close

    ratio = mom / escala.replace(0.0, np.nan)
    trigger = ratio >= t_thr

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["atr"] = atr
    out["escala"] = escala
    out["ratio"] = ratio
    out["trigger"] = trigger.astype(float)

    return out


def generate_signals(df, n, t_thr, e, atr_n):
    close = df["close"]
    ind = indicators(df, n, t_thr, e, atr_n)

    trigger = ind["trigger"].fillna(0).astype(bool)
    trigger_prev = trigger.shift(1).fillna(False).astype(bool)

    # hora del broker: excluir barras de las 00:00 de la ejecucion
    operable = pd.Series(True, index=df.index)
    try:
        operable = df.index.hour != 0
        operable = pd.Series(operable, index=df.index)
    except AttributeError:
        operable = pd.Series(True, index=df.index)

    raw_entry = trigger & (~trigger_prev)
    entry_signal = (raw_entry & operable).to_numpy()

    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    n_bars = len(df)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1
    peak = -np.inf
    max_hold = 2 * n

    for t in range(n_bars):
        if in_position:
            c = close_vals[t]
            if c > peak:
                peak = c

            a = atr_vals[t]
            bars_held = t - entry_idx

            exit_cond = False
            if operable.iloc[t]:
                if not np.isnan(a) and c <= peak - e * a:
                    exit_cond = True
                if bars_held >= max_hold:
                    exit_cond = True

                if exit_cond:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    peak = -np.inf
                    continue

        if (not in_position) and entry_signal[t]:
            entries[t] = True
            in_position = True
            entry_idx = t
            peak = close_vals[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits