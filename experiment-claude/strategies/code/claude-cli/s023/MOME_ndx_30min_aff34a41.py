import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_gap": (0.2, 3.0, "float"),
    "n_gap": (5, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _first_bar_of_session_mask(df):
    # Primera barra de cada sesion: aquella cuya fecha de calendario difiere
    # de la fecha de la barra inmediatamente anterior (dato ya cerrado).
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    is_first = dates != prev_dates
    is_first.iloc[0] = False  # sin sesion previa con la que comparar
    return is_first


def indicators(df, umbral_gap, n_gap, hold_bars):
    is_first = _first_bar_of_session_mask(df)
    prev_close = df["close"].shift(1)

    # gap solo esta definido en la primera barra de cada sesion: compara la
    # apertura de hoy con el cierre de la ultima barra de la sesion previa.
    gap = pd.Series(np.nan, index=df.index)
    gap.loc[is_first] = df["open"].loc[is_first] / prev_close.loc[is_first] - 1.0

    # Serie "densa" solo con los gaps de sesion (sin los NaN intradia), para
    # que el rolling no se quede sin datos por culpa de las barras intermedias.
    gap_sessions = gap.dropna()
    gap_std_sessions = (
        gap_sessions.rolling(window=n_gap, min_periods=n_gap).std().shift(1)
    )
    # shift(1) sobre la serie de sesiones: el umbral de hoy usa solo las
    # n_gap sesiones ANTERIORES, nunca el gap de la sesion actual.
    gap_std = gap_std_sessions.reindex(df.index).ffill()

    confirm_bar = (df["close"] > df["open"]).astype(float)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["gap_std"] = gap_std
    out["gap_zscore"] = gap / gap_std.replace(0.0, np.nan)
    out["is_first_bar"] = is_first.astype(float)
    out["confirm_bar"] = confirm_bar
    return out


def generate_signals(df, umbral_gap, n_gap, hold_bars):
    ind = indicators(df, umbral_gap, n_gap, hold_bars)

    is_first = ind["is_first_bar"] > 0.5
    confirm = ind["confirm_bar"] > 0.5
    gap = ind["gap"]
    gap_std = ind["gap_std"]
    valid_std = gap_std.notna() & (gap_std > 0.0)

    entry_signal = (
        is_first & confirm & valid_std & (gap > umbral_gap * gap_std)
    ).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    signal_arr = entry_signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_stop = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = close_arr[i] < entry_stop
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False

        if (not in_position) and signal_arr[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            entry_stop = low_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s