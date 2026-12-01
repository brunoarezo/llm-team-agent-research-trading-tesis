import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.3, 2.5, "float"),
    "n_dias": (10, 60, "int"),
    "k_barras": (1, 6, "int"),
}


def indicators(df, gap_mult, n_dias, k_barras):
    close = df["close"]
    open_ = df["open"]

    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar = dates.ne(dates.shift(1))

    prev_bar_close = close.shift(1)

    gap = pd.Series(np.nan, index=df.index)
    valid = is_first_bar & prev_bar_close.notna()
    gap[valid] = np.log(open_[valid]) - np.log(prev_bar_close[valid])

    abs_gap = gap.abs()

    daily_abs_gap = abs_gap.dropna()
    median_abs_gap_daily = (
        daily_abs_gap.rolling(window=n_dias, min_periods=n_dias)
        .median()
        .shift(1)
    )
    median_abs_gap = median_abs_gap_daily.reindex(df.index)

    threshold = gap_mult * median_abs_gap

    prev_session_close = prev_bar_close.where(is_first_bar).ffill()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["abs_gap"] = abs_gap
    out["median_abs_gap"] = median_abs_gap
    out["threshold"] = threshold
    out["prev_session_close"] = prev_session_close
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, gap_mult, n_dias, k_barras):
    ind = indicators(df, gap_mult, n_dias, k_barras)

    gap = ind["gap"]
    threshold = ind["threshold"]
    is_first_bar = ind["is_first_bar"].astype(bool)
    prev_session_close = ind["prev_session_close"]
    close = df["close"]

    cond = is_first_bar & (gap > 0) & (gap > threshold)
    entries = cond.fillna(False)
    entries = pd.Series(entries.values, index=df.index)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    close_values = close.values
    prev_close_values = prev_session_close.values
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        if pos >= n - 1:
            continue
        ref_close = prev_close_values[pos]
        end_pos = min(pos + k_barras, n - 1)
        exit_pos = end_pos
        for j in range(pos + 1, end_pos + 1):
            if close_values[j] < ref_close:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits