import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (14, 72, "int"),
    "drop_mult": (1.0, 2.0, "float"),
    "close_pos": (0.5, 0.7, "float"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, atr_len, drop_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_rel = atr / close

    bar_return = close / open_ - 1.0

    rng = (high - low)
    rng_safe = rng.replace(0.0, np.nan)
    close_pos_val = (close - low) / rng_safe

    session_date = pd.Series(df.index.date, index=df.index)
    bar_idx_in_session = session_date.groupby(session_date).cumcount()
    session_size = session_date.map(session_date.value_counts())
    is_last_bar_of_session = (bar_idx_in_session == (session_size - 1))

    drop_threshold = -drop_mult * atr_rel

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_rel": atr_rel,
            "bar_return": bar_return,
            "close_pos_val": close_pos_val,
            "drop_threshold": drop_threshold,
            "bar_idx_in_session": bar_idx_in_session.astype(float),
            "is_last_bar_of_session": is_last_bar_of_session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, drop_mult, close_pos, hold_bars):
    ind = indicators(df, atr_len, drop_mult, close_pos, hold_bars)

    valid = ind["atr_rel"].notna() & ind["close_pos_val"].notna()
    capitulation = (
        valid
        & (ind["bar_return"] < ind["drop_threshold"])
        & (ind["close_pos_val"] > close_pos)
        & (ind["bar_idx_in_session"] > 0)
    )

    # La señal se confirma con la barra ya cerrada; la entrada ocurre
    # en la apertura de la barra siguiente.
    signal = capitulation.shift(1).fillna(False)

    n = len(df)
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    session_dates = np.array([d.toordinal() for d in pd.Series(df.index.date, index=df.index)])
    is_last_bar = ind["is_last_bar_of_session"].fillna(0.0).to_numpy()
    sig = signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_high = np.nan
    entry_session = -1

    for i in range(n):
        exited_here = False
        if in_position:
            bars_held = i - entry_i
            hit_target = closes[i] > entry_high
            time_exit = bars_held >= hold_bars
            session_end = (session_dates[i] != entry_session) or (is_last_bar[i] > 0.5)
            if hit_target or time_exit or session_end:
                exits[i] = True
                in_position = False
                exited_here = True

        if (not in_position) and sig[i] and not exited_here:
            entries[i] = True
            in_position = True
            entry_i = i
            entry_high = highs[i]
            entry_session = session_dates[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits