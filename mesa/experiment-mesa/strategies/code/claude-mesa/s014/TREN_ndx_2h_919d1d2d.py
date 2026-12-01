import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n": (20, 150, "int"),
    "p": (1, 10, "int"),
    "p_out": (2, 10, "int"),
}


def _operable_mask(df):
    return df.index.hour != 0


def _nth_order_stat(arr, k, largest):
    valid = arr[~np.isnan(arr)]
    if valid.shape[0] < k:
        return np.nan
    if largest:
        s = np.sort(valid)[::-1]
    else:
        s = np.sort(valid)
    return s[k - 1]


def _rolling_nth_on_compact(compact_close, window, k, largest):
    if compact_close.shape[0] == 0:
        return compact_close.copy()
    return compact_close.rolling(window=window, min_periods=window).apply(
        lambda arr: _nth_order_stat(np.asarray(arr, dtype=float), k, largest),
        raw=True,
    )


def _project_to_full_index(df, compact_series_inclusive, compact_series_excl_current, operable_mask):
    full_from_inclusive = compact_series_inclusive.reindex(df.index, method="ffill")
    full_from_excl = compact_series_excl_current.reindex(df.index, method="ffill")
    result = full_from_inclusive.copy()
    result[operable_mask] = full_from_excl[operable_mask]
    return result


def _thresholds(df, n, p, p_out):
    operable = _operable_mask(df)
    m = int(round(n / 2))

    close_op = df["close"].where(operable)
    compact_close = close_op.dropna()

    # p-th highest close over n operable bars immediately preceding t
    c_incl = _rolling_nth_on_compact(compact_close, n, p, largest=True)
    c_excl = c_incl.shift(1)
    C = _project_to_full_index(df, c_incl, c_excl, operable)

    # p_out-th lowest close over m operable bars immediately preceding t
    d_incl = _rolling_nth_on_compact(compact_close, m, p_out, largest=False)
    d_excl = d_incl.shift(1)
    D = _project_to_full_index(df, d_incl, d_excl, operable)

    return C, D, operable, m


def indicators(df, n, p, p_out):
    C, D, operable, m = _thresholds(df, n, p, p_out)
    out = pd.DataFrame(index=df.index)
    out["C_entry_threshold"] = C
    out["D_exit_threshold"] = D
    out["operable"] = operable.astype(float)
    out["m"] = float(m)
    return out


def generate_signals(df, n, p, p_out):
    C, D, operable, m = _thresholds(df, n, p, p_out)

    close = df["close"].to_numpy(dtype=float)
    C_arr = C.to_numpy(dtype=float)
    D_arr = D.to_numpy(dtype=float)
    operable_arr = np.asarray(operable)

    cond_entry_raw = (close > C_arr) & ~np.isnan(C_arr)
    cond_exit_raw = (close < D_arr) & ~np.isnan(D_arr)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    flat = True
    bars_in_pos = 0
    pending_exit = False
    cycle_budget = 6 * n

    for i in range(n_bars):
        if flat:
            if operable_arr[i] and cond_entry_raw[i]:
                entries[i] = True
                flat = False
                bars_in_pos = 1
                pending_exit = False
            continue

        bars_in_pos += 1
        do_exit = False

        if pending_exit:
            do_exit = True
            pending_exit = False
        elif cond_exit_raw[i]:
            if operable_arr[i]:
                do_exit = True
            else:
                pending_exit = True

        if not do_exit and bars_in_pos >= cycle_budget:
            do_exit = True

        if do_exit:
            exits[i] = True
            flat = True
            bars_in_pos = 0
            pending_exit = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s