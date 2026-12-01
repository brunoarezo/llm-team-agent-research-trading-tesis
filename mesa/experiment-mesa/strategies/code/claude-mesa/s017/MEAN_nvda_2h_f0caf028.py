import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_sweep": (0.3, 2.4, "float"),
    "w_sigma": (15, 250, "int"),
    "f_target": (0.25, 1.5, "float"),
}


def _session_structure(df):
    """Calcula el id de sesion (fecha del broker), la hora de cada barra,
    las mascaras de barras operables/entrada y el minimo operable de la
    sesion anterior (prev_low), todo sin usar informacion futura."""
    idx = df.index
    session_date = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    operable = hour.isin([16, 18, 20, 22])
    entry_hours = hour.isin([16, 18, 20])

    session_op_low = df["low"].where(operable).groupby(session_date).min()
    prev_session_low = session_op_low.shift(1)
    prev_low = session_date.map(prev_session_low)
    prev_low.index = idx

    return session_date, hour, operable, entry_hours, prev_low


def _intrasession_sigma(df, session_date, w_sigma):
    """Desviacion tipica rodante de retornos cierre-a-cierre, excluyendo el
    salto nocturno entre sesiones, desplazada una barra para no usar el
    propio retorno de la barra evaluada (sin look-ahead)."""
    close = df["close"]
    ret = close.pct_change()
    session_change = session_date.ne(session_date.shift(1))
    ret_intra = ret.mask(session_change, np.nan)

    min_periods = max(5, int(w_sigma) // 3)
    rolling_std = ret_intra.rolling(window=int(w_sigma), min_periods=min_periods).std()
    sigma = rolling_std.shift(1)
    return sigma


def indicators(df, k_sweep, w_sigma, f_target):
    session_date, hour, operable, entry_hours, prev_low = _session_structure(df)
    sigma = _intrasession_sigma(df, session_date, w_sigma)

    threshold = prev_low * (1.0 - k_sweep * sigma)

    out = pd.DataFrame(index=df.index)
    out["prev_low"] = prev_low
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["entry_hour_mask"] = entry_hours.astype(float)
    out["operable_mask"] = operable.astype(float)
    return out


def generate_signals(df, k_sweep, w_sigma, f_target):
    session_date, hour, operable, entry_hours, prev_low = _session_structure(df)
    sigma = _intrasession_sigma(df, session_date, w_sigma)
    threshold = prev_low * (1.0 - k_sweep * sigma)

    low = df["low"]
    high = df["high"]
    close = df["close"]

    candidate = entry_hours & (low <= threshold) & (close > prev_low)
    candidate = candidate.fillna(False).to_numpy()

    hour_arr = hour.to_numpy()
    session_codes = pd.factorize(session_date)[0]
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_session = -1
    target_price = np.nan
    last_entered_session = -2  # sesion ya usada (una operacion por sesion)

    for i in range(n):
        if in_position:
            hit_target = close_arr[i] >= target_price
            last_bar_of_session = (hour_arr[i] == 22) and (session_codes[i] == entry_session)
            if hit_target or last_bar_of_session:
                exits[i] = True
                in_position = False
        else:
            if candidate[i] and session_codes[i] != last_entered_session:
                entries[i] = True
                in_position = True
                entry_session = session_codes[i]
                last_entered_session = session_codes[i]
                rng = high_arr[i] - low_arr[i]
                target_price = close_arr[i] + f_target * rng

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits