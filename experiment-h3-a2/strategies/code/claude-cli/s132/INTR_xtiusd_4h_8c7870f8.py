import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_previas": (2, 12, "int"),
    "umbral_ret": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 18, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_barras_previas, umbral_ret, atr_n, hold_bars):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_monday = weekday == 0
    is_first_monday_bar = is_monday & ~is_monday.shift(1, fill_value=False)

    fri_close = close.shift(1)
    fri_close_prev = close.shift(1 + n_barras_previas)

    ret_fri_atr = (fri_close - fri_close_prev) / atr_prev

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["fri_close"] = fri_close
    out["fri_close_prev"] = fri_close_prev
    out["ret_fri_atr"] = ret_fri_atr
    out["is_first_monday_bar"] = is_first_monday_bar.astype(int)
    return out


def generate_signals(df, n_barras_previas, umbral_ret, atr_n, hold_bars):
    ind = indicators(df, n_barras_previas, umbral_ret, atr_n, hold_bars)
    close = df["close"]

    valid = ind["atr_prev"].notna() & ind["fri_close_prev"].notna()
    entries = (
        (ind["is_first_monday_bar"] == 1)
        & (ind["ret_fri_atr"] < -umbral_ret)
        & valid
    )

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        fri_close_level = ind["fri_close"].iloc[pos]
        window_end = min(pos + hold_bars, n - 1)
        exit_pos = window_end
        for j in range(pos + 1, window_end + 1):
            if close.iloc[j] >= fri_close_level:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits