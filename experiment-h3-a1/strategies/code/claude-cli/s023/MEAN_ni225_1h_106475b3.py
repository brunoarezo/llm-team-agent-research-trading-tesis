import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.3, 2.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (1, 10, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k_gap, n_atr, hold_bars):
    prev_close = df["close"].shift(1)
    atr = _true_range(df).rolling(window=n_atr, min_periods=n_atr).mean()

    gap = prev_close - df["open"]
    gap_threshold = k_gap * atr

    bar_range = df["high"] - df["low"]
    midpoint = df["low"] + bar_range / 2.0

    gap_bajista_relevante = gap > gap_threshold
    estabilizacion = df["close"] > midpoint
    hueco_no_cerrado = df["close"] < prev_close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["bar_midpoint"] = midpoint
    out["prev_close"] = prev_close
    out["gap_bajista_relevante"] = gap_bajista_relevante
    out["estabilizacion"] = estabilizacion
    out["hueco_no_cerrado"] = hueco_no_cerrado
    return out


def generate_signals(df, k_gap, n_atr, hold_bars):
    ind = indicators(df, k_gap, n_atr, hold_bars)

    entry_condition = (
        ind["gap_bajista_relevante"]
        & ind["estabilizacion"]
        & ind["hueco_no_cerrado"]
    )
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    prev_close_at_entry = np.nan

    close = df["close"].values
    prev_close_arr = ind["prev_close"].values
    entry_cond_arr = entry_condition.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                prev_close_at_entry = prev_close_arr[i]
        else:
            bars_since_entry = i - entry_idx
            gap_closed = (
                not np.isnan(prev_close_at_entry)
                and close[i] >= prev_close_at_entry
            )
            time_stop = bars_since_entry >= hold_bars

            if gap_closed or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                prev_close_at_entry = np.nan

    return entries, exits