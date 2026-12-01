import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 30, "int"),
    "k": (0.1, 1.5, "float"),
    "h": (4, 10, "int"),
}


def _atr(df, period=50):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n, k, h):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    atr = _atr(df, 50)

    # Ventana reciente que termina en t (incluye t): n barras -> low mínimo
    l_rec = low.rolling(n, min_periods=n).min()
    h_rec_incl = high.rolling(n, min_periods=n).max()

    # Ventana anterior disjunta: n barras inmediatamente antes de la ventana reciente
    l_prev = low.shift(n).rolling(n, min_periods=n).min()

    # H_rec excluye la barra t: max de high entre t-n..t-1
    h_rec = high.shift(1).rolling(n, min_periods=n).max()

    floor_shift = l_rec - l_prev
    floor_shift_atr = floor_shift / atr

    dist_to_ceiling_atr = (h_rec - close) / atr

    range_rec = (h_rec - l_rec)
    pos_in_range = (close - l_rec) / range_rec.replace(0, np.nan)

    out = pd.DataFrame({
        "atr": atr,
        "l_rec": l_rec,
        "l_prev": l_prev,
        "h_rec": h_rec,
        "h_rec_incl": h_rec_incl,
        "floor_shift": floor_shift,
        "floor_shift_atr": floor_shift_atr,
        "dist_to_ceiling_atr": dist_to_ceiling_atr,
        "pos_in_range": pos_in_range,
    }, index=df.index)

    return out


def generate_signals(df, n, k, h):
    ind = indicators(df, n, k, h)

    close = df["close"]
    atr = ind["atr"]
    l_rec = ind["l_rec"]
    l_prev = ind["l_prev"]
    h_rec = ind["h_rec"]

    is_valid = atr.notna() & l_rec.notna() & l_prev.notna() & h_rec.notna()

    # No operar en la barra de 00:00 del broker
    not_midnight = df.index.hour != 0

    cond_floor_up = (l_rec >= l_prev + k * atr)
    cond_not_at_ceiling = (close <= h_rec - 0.25 * atr)
    cond_upper_half = (close > l_rec + 0.5 * (h_rec - l_rec))

    entries = (
        is_valid
        & pd.Series(not_midnight, index=df.index)
        & cond_floor_up
        & cond_not_at_ceiling
        & cond_upper_half
    )
    entries = entries.fillna(False)

    n_bars = len(df)
    idx_pos = np.arange(n_bars)

    exit_arr = np.zeros(n_bars, dtype=bool)
    l_prev_arr = l_prev.to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()
    hours = df.index.hour.to_numpy()

    active = False
    entry_idx = -1
    entry_l_prev = np.nan

    for i in range(n_bars):
        if active:
            broke_floor = close_arr[i] < entry_l_prev
            time_exit = (i - entry_idx) >= h
            should_exit = broke_floor or time_exit
            if should_exit:
                exit_i = i
                # si cae en barra de 00:00, liquidar en la siguiente
                while exit_i < n_bars - 1 and hours[exit_i] == 0:
                    exit_i += 1
                exit_arr[exit_i] = True
                active = False
                entry_idx = -1
                entry_l_prev = np.nan

        if (not active) and entries_arr[i]:
            active = True
            entry_idx = i
            entry_l_prev = l_prev_arr[i]

    # Si queda posición abierta al final de la serie, cerrarla en la última barra
    if active and not exit_arr[-1]:
        exit_arr[-1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits