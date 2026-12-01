import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.001, 0.015, "float"),
    "media_larga": (50, 400, "int"),
    "hold_bars": (1, 8, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_gap, media_larga, hold_bars):
    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))
    is_first_bar.iloc[0] = True

    prev_session_last_close = pd.Series(np.nan, index=df.index)
    last_close_by_session = df["close"].where(
        sess.ne(sess.shift(-1)) | (sess.index == df.index[-1]), np.nan
    )
    last_close_by_session = last_close_by_session.ffill()
    prev_session_last_close = last_close_by_session.shift(1)
    prev_session_last_close = prev_session_last_close.where(is_first_bar)
    prev_session_last_close = prev_session_last_close.ffill()

    gap = df["open"] / prev_session_last_close - 1.0

    sma_larga = df["close"].rolling(window=media_larga, min_periods=media_larga).mean()

    first_bar_up = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["session_id_change"] = is_first_bar.astype(int)
    out["gap"] = gap
    out["sma_larga"] = sma_larga
    out["first_bar_up"] = first_bar_up.astype(int)
    out["is_first_bar"] = is_first_bar.astype(int)
    return out


def generate_signals(df, umbral_gap, media_larga, hold_bars):
    sess = _session_id(df.index)
    ind = indicators(df, umbral_gap, media_larga, hold_bars)

    is_first_bar = ind["is_first_bar"].astype(bool)
    gap = ind["gap"]
    sma_larga = ind["sma_larga"]
    first_bar_up = ind["first_bar_up"].astype(bool)

    entry_condition = (
        is_first_bar
        & (gap <= -umbral_gap)
        & first_bar_up
        & (df["close"] > sma_larga)
    )

    entries = entry_condition.fillna(False)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    sess_values = sess.values
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        current_session = sess_values[pos]
        target_pos = pos + hold_bars
        # Encontrar el límite de la sesión actual
        session_end_pos = pos
        for j in range(pos, n):
            if sess_values[j] != current_session:
                break
            session_end_pos = j

        exit_pos = min(target_pos, session_end_pos)
        if exit_pos > n - 1:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits