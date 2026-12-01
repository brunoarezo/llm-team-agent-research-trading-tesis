import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rank_window": (30, 150, "int"),
    "pct_low": (0.10, 0.40, "float"),
    "exit_mult": (1.2, 3.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, atr_n, rank_window, pct_low, exit_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rank_window_i = int(rank_window)

    def _pct_rank(window):
        w = window[~np.isnan(window)]
        if w.size == 0 or np.isnan(window[-1]):
            return np.nan
        return (w < window[-1]).sum() / w.size

    atr_pct_rank = atr.rolling(rank_window_i, min_periods=rank_window_i).apply(
        _pct_rank, raw=True
    )

    atr_falling = (atr < atr.shift(1)) & (atr.shift(1) < atr.shift(2))

    rolling_low = low.rolling(atr_n, min_periods=atr_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_falling"] = atr_falling.astype(float)
    out["rolling_low"] = rolling_low
    out["close_above_low"] = (close > rolling_low).astype(float)
    return out


def generate_signals(df, atr_n, rank_window, pct_low, exit_mult, hold_max):
    ind = indicators(df, atr_n, rank_window, pct_low, exit_mult, hold_max)

    atr = ind["atr"]
    atr_pct_rank = ind["atr_pct_rank"]
    atr_falling = ind["atr_falling"].astype(bool)
    close_above_low = ind["close_above_low"].astype(bool)

    contraction = atr_pct_rank < pct_low
    raw_entry = contraction & atr_falling & close_above_low
    raw_entry = raw_entry.fillna(False)

    # Todas las condiciones se materializan con la barra previa cerrada.
    entry_signal = raw_entry.shift(1).fillna(False)

    atr_prev = atr.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_atr = np.nan
    bars_in_trade = 0
    hold_max_i = int(hold_max)

    entry_signal_arr = entry_signal.to_numpy()
    atr_prev_arr = atr_prev.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i] and not np.isnan(atr_prev_arr[i]):
                entries.iloc[i] = True
                in_position = True
                entry_atr = atr_prev_arr[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            current_atr = atr_prev_arr[i]
            expanded = (
                not np.isnan(current_atr)
                and not np.isnan(entry_atr)
                and current_atr > exit_mult * entry_atr
            )
            timed_out = bars_in_trade >= hold_max_i
            if expanded or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_atr = np.nan
                bars_in_trade = 0

    return entries, exits