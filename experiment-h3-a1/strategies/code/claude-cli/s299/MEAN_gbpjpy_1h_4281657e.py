import pandas as pd
import numpy as np

PARAM_SPACE = {
    "noct_n": (4, 10, "int"),
    "k_desp": (0.5, 2.0, "float"),
    "k_max": (2.5, 6.0, "float"),
    "hold_bars": (3, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, noct_n, k_desp, k_max, hold_bars, stop_atr):
    close = df["close"]
    atr = _atr(df, 14)

    hora_tokio = close.index.hour
    is_tokio_open = hora_tokio == 0

    ref_close = close.shift(noct_n + 1)
    noct_close = close.shift(1)

    desp = (noct_close - ref_close) / atr

    desp_on_open = desp.where(is_tokio_open)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_close"] = ref_close
    out["noct_close"] = noct_close
    out["desp"] = desp
    out["is_tokio_open"] = is_tokio_open
    out["desp_on_open"] = desp_on_open
    return out


def generate_signals(df, noct_n, k_desp, k_max, hold_bars, stop_atr):
    ind = indicators(df, noct_n, k_desp, k_max, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    desp = ind["desp"]
    is_tokio_open = ind["is_tokio_open"]
    ref_close = ind["ref_close"]
    atr = ind["atr"]

    raw_entry = (
        is_tokio_open
        & (desp < -k_desp)
        & (desp.abs() <= k_max)
        & desp.notna()
        & ref_close.notna()
        & atr.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    in_position = False
    entry_i = -1
    entry_price = np.nan
    ref_at_entry = np.nan

    close_vals = close.values
    ref_vals = ref_close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            converged = close_vals[i] >= ref_at_entry
            stopped = close_vals[i] <= entry_price - stop_atr * atr_at_entry
            timed_out = bars_held >= hold_bars

            if converged or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_price = np.nan
                ref_at_entry = np.nan
                atr_at_entry = np.nan
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            entry_price = close_vals[i]
            ref_at_entry = ref_vals[i]
            atr_at_entry = atr_vals[i]

    return entries, exits