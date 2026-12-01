import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (4, 18, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, dow_entry, ma_n, hold_bars, tp_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    tr = pd.concat(
        [
            (prev_high - prev_low),
            (prev_high - prev_close).abs(),
            (prev_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    below_ma = (prev_close < ma).astype(float)
    dow = df.index.dayofweek.to_series(index=df.index)
    is_entry_dow = (dow == dow_entry).astype(float)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "prev_close": prev_close,
            "below_ma": below_ma,
            "is_entry_dow": is_entry_dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dow_entry, ma_n, hold_bars, tp_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    prev_close = close.shift(1)

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (prev_high - prev_low),
            (prev_high - prev_close).abs(),
            (prev_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    dow = df.index.dayofweek.to_series(index=df.index)
    is_first_bar_of_day = dow.ne(dow.shift(1))

    entries = (dow == dow_entry) & is_first_bar_of_day & (prev_close < ma) & ma.notna() & prev_close.notna()
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        exit_i = min(i + hold_bars, n - 1)

        if not np.isnan(entry_atr) and entry_atr > 0:
            j_end = min(i + hold_bars, n - 1)
            for j in range(i + 1, j_end + 1):
                ret = close_vals[j] - entry_price
                if ret >= tp_atr * entry_atr:
                    exit_i = j
                    break

        exits.iloc[exit_i] = True

    return entries, exits