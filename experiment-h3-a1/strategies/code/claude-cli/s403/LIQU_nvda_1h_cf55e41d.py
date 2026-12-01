import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_umbral": (0.3, 3.0, "float"),
    "atr_len": (5, 50, "int"),
    "hold_bars": (1, 10, "int"),
    "tercio_umbral": (0.5, 0.9, "float"),
}


def indicators(df, caida_umbral, atr_len, hold_bars, tercio_umbral):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_norm = atr / prev_close

    session_date = pd.Series(df.index.normalize(), index=df.index)
    first_bar_mask = session_date.ne(session_date.shift(1))

    prev_session_close = close.where(first_bar_mask).ffill().shift(1)

    bar_return = (close - prev_session_close) / prev_session_close

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    atr_threshold = -caida_umbral * atr_norm

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr_norm"] = atr_norm
    out["atr_threshold"] = atr_threshold
    out["close_position"] = close_position
    out["prev_session_close"] = prev_session_close
    out["first_bar_mask"] = first_bar_mask.astype(float)
    out["session_date"] = session_date.astype("int64")
    out["tercio_umbral"] = tercio_umbral

    return out


def generate_signals(df, caida_umbral, atr_len, hold_bars, tercio_umbral):
    ind = indicators(df, caida_umbral, atr_len, hold_bars, tercio_umbral)

    close = df["close"]
    n = len(df)

    first_bar_mask = ind["first_bar_mask"].astype(bool)
    bar_return = ind["bar_return"]
    atr_threshold = ind["atr_threshold"]
    close_position = ind["close_position"]
    prev_session_close = ind["prev_session_close"]
    session_date = ind["session_date"]

    condicion_caida = bar_return < atr_threshold
    condicion_rechazo = close_position > tercio_umbral

    entry_signal = first_bar_mask & condicion_caida & condicion_rechazo
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_vals = session_date.values
    unique_sessions = pd.unique(session_vals)
    # último índice de barra de cada sesión (para forzar salida al final de la sesión siguiente)
    last_idx_of_session = {}
    for i in range(n):
        last_idx_of_session[session_vals[i]] = i

    in_position = False
    entry_idx = None
    entry_session_rank = None
    target_close = None

    # mapa sesión -> rank para saber "sesión siguiente"
    session_rank = {s: r for r, s in enumerate(unique_sessions)}

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cur_session_rank = session_rank[session_vals[i]]

            # salida forzada: última barra de la sesión siguiente a la de entrada
            next_session_rank = entry_session_rank + 1
            is_last_bar_of_next_session = (
                cur_session_rank == next_session_rank
                and (i == n - 1 or session_rank[session_vals[i + 1]] != next_session_rank)
            )

            hit_target = close.iloc[i] > target_close if not pd.isna(target_close) else False
            hit_hold = bars_held >= hold_bars

            if hit_target or hit_hold or is_last_bar_of_next_session:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_session_rank = None
                target_close = None

        if not in_position and entry_signal.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_session_rank = session_rank[session_vals[i]]
            target_close = prev_session_close.iloc[i]

    return entries, exits