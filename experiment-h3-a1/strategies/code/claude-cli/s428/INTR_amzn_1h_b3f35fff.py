import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_atr": (0.05, 1.0, "float"),
    "atr_len": (5, 50, "int"),
    "hold_bars": (1, 10, "int"),
    "require_off_low": (0, 1, "int"),
}


def indicators(df, gap_atr, atr_len, hold_bars, require_off_low):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    # Fecha de cada barra, usando solo informacion de esa misma barra o anteriores.
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    is_first_of_day = (dates != prev_dates) | prev_dates.isna()

    # Retorno nocturno: solo tiene sentido en la primera barra del dia, donde
    # prev_close es el cierre de la ultima barra de la sesion ANTERIOR (ya ocurrida).
    r_on = (open_ / prev_close) - 1.0
    threshold = -gap_atr * (atr_prev / prev_close)

    out = pd.DataFrame(index=df.index)
    out["r_on"] = r_on
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["threshold"] = threshold
    out["is_first_of_day"] = is_first_of_day.astype(float)
    out["off_low_gap"] = close - low
    return out


def generate_signals(df, gap_atr, atr_len, hold_bars, require_off_low):
    ind = indicators(df, gap_atr, atr_len, hold_bars, require_off_low)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dates = np.array(df.index.date)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    r_on = ind["r_on"].to_numpy()
    thr = ind["threshold"].to_numpy()
    is_first = ind["is_first_of_day"].to_numpy().astype(bool)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    for i in range(n):
        # --- Gestion de salida (solo usa info de la barra i y anteriores) ---
        if in_position:
            bars_held = i - entry_i
            # Si la fecha de la barra actual ya es distinta a la fecha de
            # entrada, significa que la sesion de entrada ya termino (esto se
            # detecta comparando contra la barra anterior, nunca contra una
            # barra futura).
            new_day = dates[i] != dates[entry_i]
            if bars_held >= hold_bars or new_day:
                exits_arr[i] = True
                in_position = False

        # --- Gestion de entrada ---
        if not in_position and is_first[i]:
            r = r_on[i]
            t = thr[i]
            if not np.isnan(r) and not np.isnan(t):
                off_low_ok = True
                if require_off_low == 1:
                    off_low_ok = close[i] > low[i]
                if r <= t and off_low_ok:
                    entries_arr[i] = True
                    in_position = True
                    entry_i = i

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits