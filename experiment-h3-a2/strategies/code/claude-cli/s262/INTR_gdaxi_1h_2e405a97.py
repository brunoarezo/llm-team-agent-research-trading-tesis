import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.15, 1.2, "float"),
    "gap_min": (0.1, 1.0, "float"),
    "atr_n": (5, 40, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    # Identifica el día de sesión (fecha calendario) de cada barra.
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k_atr, gap_min, atr_n, hold_bars, stop_atr):
    session = _session_id(df.index)
    is_first_bar = session.ne(session.shift(1)).fillna(True)

    tr = _true_range(df)
    # Media de rango verdadero calculada solo con información pasada
    # (shift(1) evita usar la barra actual en su propia normalización).
    atr = tr.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    prev_close_bar = df["close"].shift(1)
    # Cierre de la última barra de la sesión previa: el shift(1) trae
    # el cierre anterior; solo es válido en la primera barra de sesión,
    # donde ese "cierre anterior" pertenece efectivamente a la sesión previa.
    prev_session_close = prev_close_bar.where(is_first_bar)
    prev_session_close = prev_session_close.ffill()

    open_bar_return = (df["close"] - df["open"]) / df["open"]

    gap = (prev_session_close - df["close"]) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["atr"] = atr
    out["prev_session_close"] = prev_session_close
    out["open_bar_return"] = open_bar_return
    out["bar_drop_atr"] = -open_bar_return * df["open"] / atr.replace(0, np.nan)
    out["gap_atr"] = gap
    return out


def generate_signals(df, k_atr, gap_min, atr_n, hold_bars, stop_atr):
    ind = indicators(df, k_atr, gap_min, atr_n, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar = ind["is_first_bar"].to_numpy()
    atr = ind["atr"].to_numpy()
    prev_session_close = ind["prev_session_close"].to_numpy()
    bar_drop_atr = ind["bar_drop_atr"].to_numpy()
    gap_atr = ind["gap_atr"].to_numpy()

    close = df["close"].to_numpy()
    session = _session_id(df.index).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n - 1:
        valid = (
            is_first_bar[i]
            and not np.isnan(atr[i])
            and atr[i] > 0
            and not np.isnan(prev_session_close[i])
            and close[i] < df["open"].to_numpy()[i]
            and bar_drop_atr[i] >= k_atr
            and gap_atr[i] >= gap_min
        )
        if valid:
            entry_idx = i + 1
            if entry_idx < n:
                entries_arr[entry_idx] = True
                entry_price = df["open"].to_numpy()[entry_idx]
                entry_session = session[entry_idx]
                target_close = prev_session_close[i]
                stop_level = entry_price - stop_atr * atr[i]

                exit_idx = None
                j = entry_idx
                bars_held = 0
                while j < n:
                    # No cruzar a la siguiente sesión: el horizonte
                    # termina dentro de la misma sesión europea.
                    if session[j] != entry_session:
                        exit_idx = j - 1 if j - 1 >= entry_idx else entry_idx
                        break
                    if j > entry_idx:
                        bars_held += 1
                        # Objetivo: se ha cerrado el hueco.
                        if close[j] >= target_close:
                            exit_idx = j
                            break
                        # Stop de protección.
                        if close[j] <= stop_level:
                            exit_idx = j
                            break
                        if bars_held >= hold_bars:
                            exit_idx = j
                            break
                    j += 1
                if exit_idx is None:
                    exit_idx = min(j, n - 1) if j < n else n - 1
                exits_arr[exit_idx] = True
                i = exit_idx + 1
                continue
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits