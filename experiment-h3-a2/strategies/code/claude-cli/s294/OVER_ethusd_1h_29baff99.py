import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "ret_bars": (3, 12, "int"),
    "hold_bars": (24, 72, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_entrada, ret_bars, hold_bars, stop_atr, atr_n):
    ret_weakness = df["close"].pct_change(ret_bars)
    atr = _atr(df, atr_n)
    is_friday = (df.index.dayofweek == 4)
    is_entry_hour = (df.index.hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["ret_weakness"] = ret_weakness
    out["atr"] = atr
    out["is_friday"] = is_friday
    out["is_entry_hour"] = is_entry_hour
    return out


def generate_signals(df, hora_entrada, ret_bars, hold_bars, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, ret_bars, hold_bars, stop_atr, atr_n)

    entries = (
        ind["is_friday"]
        & ind["is_entry_hour"]
        & (ind["ret_weakness"] < 0)
    ).fillna(False)

    n = len(df)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values

    for i in entry_idx:
        entry_price = close[i]
        atr_at_entry = atr_vals[i]
        stop_level = entry_price - stop_atr * atr_at_entry if not np.isnan(atr_at_entry) else -np.inf

        time_exit_idx = i + hold_bars
        exit_idx = None

        # walk forward bar by bar looking for early stop trigger
        j_end = min(time_exit_idx, n - 1)
        for j in range(i + 1, j_end + 1):
            if close[j] <= stop_level:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = min(time_exit_idx, n - 1)

        exits.iloc[exit_idx] = True

    return entries, exits