import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_entrada": (0.3, 2.5, "float"),
    "n_vol": (5, 30, "int"),
    "n_ma": (10, 100, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_max": (2, 13, "int"),
}

# Numero de barras de 30min que forman "la primera hora" de sesion.
# Fijo (no es parametro libre): con barras de 30min, 2 barras = 1 hora.
_N_APERTURA = 2


def _session_id(df):
    idx = df.index
    raw = idx.year * 10000 + idx.month * 100 + idx.day
    return pd.Series(raw, index=idx)


def indicators(df, k_entrada, n_vol, n_ma, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_vol, min_periods=n_vol).mean()

    session = _session_id(df)
    bar_idx_in_session = df.groupby(session).cumcount()
    session_open = df.groupby(session)["open"].transform("first")

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    atr_safe = atr.replace(0, np.nan)
    displacement = (close - session_open) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["session_open"] = session_open
    out["bar_idx_in_session"] = bar_idx_in_session
    out["ma"] = ma
    out["displacement"] = displacement
    return out


def generate_signals(df, k_entrada, n_vol, n_ma, stop_atr, hold_max):
    ind = indicators(df, k_entrada, n_vol, n_ma, stop_atr, hold_max)

    session = _session_id(df)
    day_size = df.groupby(session)["close"].transform("size").to_numpy()

    close = df["close"].to_numpy()
    bar_idx = ind["bar_idx_in_session"].to_numpy()
    atr = ind["atr"].to_numpy()
    ma = ind["ma"].to_numpy()
    displacement = ind["displacement"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            is_last_bar = bar_idx[i] == (day_size[i] - 1)
            hit_stop = close[i] <= stop_level
            timed_out = bars_held >= hold_max
            if is_last_bar or hit_stop or timed_out:
                exits[i] = True
                in_position = False
                stop_level = np.nan
                bars_held = 0
            continue

        if bar_idx[i] != (_N_APERTURA - 1):
            continue
        if np.isnan(atr[i]) or np.isnan(ma[i]) or np.isnan(displacement[i]):
            continue
        if atr[i] <= 0:
            continue

        if displacement[i] <= -k_entrada and close[i] > ma[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            stop_level = close[i] - stop_atr * atr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits