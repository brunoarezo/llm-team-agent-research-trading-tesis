import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (11, 17, "int"),
    "hold_bars": (2, 20, "int"),
    "tp_atr": (0.5, 5.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, entry_hour, hold_bars, tp_atr, atr_n):
    idx = df.index
    weekday = idx.dayofweek
    hour = idx.hour

    # Retorno de la barra ya cerrada (open->close de la propia barra, sin mirar al futuro)
    bar_return = df["close"] / df["open"] - 1.0

    # ATR causal: usa el cierre previo (shift(1)), no el actual ni futuros
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    is_tue_wed = pd.Series(np.isin(weekday, [1, 2]), index=idx)
    is_entry_hour = pd.Series(hour == entry_hour, index=idx)
    weak_open = bar_return <= 0

    out = pd.DataFrame(index=idx)
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["is_tue_wed"] = is_tue_wed
    out["is_entry_hour"] = is_entry_hour
    out["weak_open"] = weak_open
    out["candidate_entry"] = is_tue_wed & is_entry_hour & weak_open & atr.notna()
    return out


def generate_signals(df, entry_hour, hold_bars, tp_atr, atr_n):
    ind = indicators(df, entry_hour, hold_bars, tp_atr, atr_n)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    cand_vals = ind["candidate_entry"].to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if cand_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            tp_hit = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and (close[i] - entry_price) >= tp_atr * entry_atr
            )
            time_exit = bars_held >= hold_bars
            if tp_hit or time_exit:
                exits.iloc[i] = True
                in_position = False

    return entries, exits