import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.001, 0.015, "float"),
    "hold_bars": (2, 8, "int"),
}


def _session_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx)


def indicators(df, umbral_gap, hold_bars):
    sess = _session_id(df)
    is_first_bar = sess.ne(sess.shift(1))

    prev_close = df["close"].shift(1)
    gap = df["open"] / prev_close - 1.0

    bar_bullish = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["session_id"] = sess.astype(str)
    out["is_first_bar"] = is_first_bar
    out["gap"] = gap
    out["bar_bullish"] = bar_bullish
    out["gap_ok"] = gap > umbral_gap
    return out


def generate_signals(df, umbral_gap, hold_bars):
    sess = _session_id(df)
    is_first_bar = sess.ne(sess.shift(1))

    prev_close = df["close"].shift(1)
    gap = df["open"] / prev_close - 1.0
    bar_bullish = df["close"] > df["open"]

    entry_signal = is_first_bar & (gap > umbral_gap) & bar_bullish

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close = df["close"].values
    low = df["low"].values
    entry_idx = df.index.get_indexer_for(df.index[entry_signal])

    sess_values = sess.values
    in_position = False
    entry_pos = -1
    entry_low = np.nan
    exit_target_pos = -1

    entry_flags = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_flags[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                entry_low = low[i]
                exit_target_pos = i + hold_bars
        else:
            same_session = sess_values[i] == sess_values[entry_pos]
            if not same_session:
                # sesión terminó sin cierre explícito; forzamos salida en
                # la última barra de la sesión anterior (i-1) ya procesada
                in_position = False
                entry_pos = -1
                entry_low = np.nan
                exit_target_pos = -1
                # re-evaluar la barra actual como posible nueva entrada
                if entry_flags[i]:
                    entries.iloc[i] = True
                    in_position = True
                    entry_pos = i
                    entry_low = low[i]
                    exit_target_pos = i + hold_bars
                continue

            broke_low = close[i] < entry_low
            time_up = i >= exit_target_pos

            if broke_low or time_up:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
                entry_low = np.nan
                exit_target_pos = -1

    return entries, exits