import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rank": (5, 30, "int"),
    "pct_low": (0.05, 0.45, "float"),
    "n_vol": (20, 120, "int"),
    "vol_pct_max": (0.5, 0.95, "float"),
    "hold_bars": (3, 40, "int"),
}


def _pct_rank_last(window):
    # window es un array numpy de solo lectura (raw=True): nunca se
    # modifica in-place, solo se lee, para evitar el error
    # "assignment destination is read-only".
    last = window[-1]
    return np.mean(window <= last)


def indicators(df, n_rank, pct_low, n_vol, vol_pct_max, hold_bars):
    close = df["close"]

    roll_min = close.rolling(window=n_rank, min_periods=n_rank).min()
    roll_max = close.rolling(window=n_rank, min_periods=n_rank).max()
    roll_median = close.rolling(window=n_rank, min_periods=n_rank).median()

    rng = (roll_max - roll_min).replace(0, np.nan)
    range_pos = (close - roll_min) / rng

    returns = close.pct_change()
    realized_vol = returns.rolling(window=n_rank, min_periods=n_rank).std()

    vol_rank = realized_vol.rolling(window=n_vol, min_periods=n_vol).apply(
        _pct_rank_last, raw=True
    )

    out = pd.DataFrame(
        {
            "range_pos": range_pos,
            "roll_median": roll_median,
            "realized_vol": realized_vol,
            "vol_rank": vol_rank,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rank, pct_low, n_vol, vol_pct_max, hold_bars):
    ind = indicators(df, n_rank, pct_low, n_vol, vol_pct_max, hold_bars)

    close = df["close"]
    range_pos = ind["range_pos"]
    roll_median = ind["roll_median"]
    vol_rank = ind["vol_rank"]

    entry_cond = (
        (range_pos < pct_low)
        & (vol_rank <= vol_pct_max)
        & range_pos.notna()
        & vol_rank.notna()
    )

    n = len(df)
    # Arrays nuevos y de escritura propia (no vistas de solo lectura),
    # así la asignación por índice dentro del bucle es siempre válida.
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_cond_vals = entry_cond.to_numpy()
    close_vals = close.to_numpy()
    median_vals = roll_median.to_numpy()

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            med = median_vals[i]
            cond_median = (not np.isnan(med)) and (close_vals[i] > med)
            cond_hold = bars_since_entry >= hold_bars
            if cond_median or cond_hold:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits