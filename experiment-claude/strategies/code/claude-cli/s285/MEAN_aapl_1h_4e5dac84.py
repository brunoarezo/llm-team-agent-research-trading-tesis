import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "g": (0.3, 2.5, "float"),
    "s": (0.2, 2.0, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _session_id(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, n_atr, g, s, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    sess = _session_id(df)
    is_new_session = sess.ne(sess.shift(1))
    is_new_session.iloc[0] = True

    # Cierre de la última barra de la sesión previa (conocido al abrir la
    # sesión actual: se toma el close de la barra inmediatamente anterior,
    # que solo coincide con el cierre de sesión cuando la barra actual es
    # la primera de una nueva sesión).
    prev_session_close = df["close"].shift(1)

    gap = (prev_session_close - df["open"]) / atr
    gap = gap.where(is_new_session)

    open_bar_bearish = df["close"] < df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_new_session"] = is_new_session.astype(float)
    out["prev_session_close"] = prev_session_close
    out["gap_in_atr"] = gap
    out["open_bar_bearish"] = open_bar_bearish.astype(float)
    out["stop_level"] = df["low"] - s * atr
    return out


def generate_signals(df, n_atr, g, s, hold_max):
    ind = indicators(df, n_atr, g, s, hold_max)

    sess = _session_id(df)
    is_new_session = ind["is_new_session"].astype(bool)

    entry_condition = (
        is_new_session
        & (ind["gap_in_atr"] > g)
        & ind["open_bar_bearish"].astype(bool)
        & ind["atr"].notna()
        & ind["prev_session_close"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    prev_close_target = np.nan
    stop_price = np.nan
    entry_sess = None

    close_vals = df["close"].values
    low_vals = df["low"].values
    sess_vals = sess.values

    for i in range(n):
        if not in_position:
            if entry_condition.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                prev_close_target = ind["prev_session_close"].iloc[i]
                stop_price = ind["stop_level"].iloc[i]
                entry_sess = sess_vals[i]
        else:
            bars_held = i - entry_idx
            is_last_bar_of_session = (
                i == n - 1 or sess_vals[i + 1] != entry_sess
            )
            hit_stop = low_vals[i] < stop_price
            recovered = close_vals[i] >= prev_close_target
            forced = bars_held >= hold_max

            if hit_stop or recovered or is_last_bar_of_session or forced:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_sess = None

    return entries, exits