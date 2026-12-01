import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "pct_lookback": (10, 100, "int"),
    "pct_threshold": (0.5, 0.99, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_stop_mult": (0.5, 4.0, "float"),
}


def indicators(df, atr_period, pct_lookback, pct_threshold, hold_bars, atr_stop_mult):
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
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Percentil causal (trailing) del ATR: posicion del ATR actual dentro
    # de su propia ventana pasada, sin usar informacion futura.
    atr_pct_rank = atr.rolling(pct_lookback, min_periods=pct_lookback).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    # Marca causal de "ultima barra de 4h del dia calendario": se calcula
    # unicamente a partir del propio timestamp de la barra (+4h) y no
    # depende de ninguna barra vecina, por lo que no hay adelanto de datos.
    next_bar_date = (df.index + pd.Timedelta(hours=4)).date
    curr_bar_date = df.index.date
    is_last_bar_of_day = pd.Series(next_bar_date != curr_bar_date, index=df.index)

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    is_friday_close = (dayofweek == 4) & is_last_bar_of_day

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["is_friday_close"] = is_friday_close.astype(float)
    return out


def generate_signals(df, atr_period, pct_lookback, pct_threshold, hold_bars, atr_stop_mult):
    ind = indicators(df, atr_period, pct_lookback, pct_threshold, hold_bars, atr_stop_mult)

    atr = ind["atr"]
    atr_pct_rank = ind["atr_pct_rank"]
    is_friday_close = ind["is_friday_close"] > 0.5

    valid = atr.notna() & atr_pct_rank.notna()
    raw_entries = is_friday_close & valid & (atr_pct_rank < pct_threshold)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = atr.to_numpy()

    entry_positions = np.flatnonzero(raw_entries.to_numpy())

    for i in entry_positions:
        entry_price = close_vals[i]
        stop_level = entry_price - atr_stop_mult * atr_vals[i]
        planned_exit = min(i + hold_bars, n - 1)

        actual_exit = planned_exit
        for j in range(i + 1, planned_exit + 1):
            if low_vals[j] <= stop_level:
                actual_exit = j
                break

        entries.iloc[i] = True
        exits.iloc[actual_exit] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits