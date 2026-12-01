import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 16, "int"),
    "crash_pct": (2.0, 8.0, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_pct": (1.0, 5.0, "float"),
}


def _prev_session_return(df):
    # Retorno de la sesión (día hábil) completa: close de la última barra del
    # día dividido por el open de la primera barra de ese mismo día, en %.
    dates = df.index.normalize()
    day_open = df["open"].groupby(dates).transform("first")
    day_close = df["close"].groupby(dates).transform("last")
    session_ret = (day_close / day_open - 1.0) * 100.0

    # Para cada barra, el retorno de la sesión ANTERIOR ya cerrada: tomamos el
    # valor de session_ret correspondiente al último timestamp de cada día y
    # lo desplazamos una posición en la serie de días únicos (sin usar
    # información futura: solo usamos días ya finalizados).
    last_per_day = session_ret.groupby(dates).transform("last")
    unique_days = pd.Series(dates.unique()).sort_values()
    day_to_ret = {}
    ordered_rets = []
    for d in unique_days:
        mask = dates == d
        ordered_rets.append(last_per_day[mask].iloc[0])
    prev_ret_by_day = {}
    for i, d in enumerate(unique_days):
        prev_ret_by_day[d] = ordered_rets[i - 1] if i > 0 else np.nan

    prev_session_ret = dates.map(prev_ret_by_day)
    return pd.Series(prev_session_ret, index=df.index, dtype=float)


def indicators(df, entry_hour, crash_pct, hold_bars, stop_pct):
    out = pd.DataFrame(index=df.index)
    out["hour"] = df.index.hour
    out["prev_session_return_pct"] = _prev_session_return(df)
    out["is_entry_hour"] = (out["hour"] == entry_hour).astype(int)
    out["prev_session_ok"] = (out["prev_session_return_pct"] >= -crash_pct).astype(int)
    return out


def generate_signals(df, entry_hour, crash_pct, hold_bars, stop_pct):
    ind = indicators(df, entry_hour, crash_pct, hold_bars, stop_pct)

    entries = (ind["is_entry_hour"] == 1) & (ind["prev_session_ok"] == 1)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_price = close[i]
        target_i = min(i + hold_bars, n - 1)
        exit_i = target_i
        for j in range(i + 1, target_i + 1):
            ret = (close[j] / entry_price - 1.0) * 100.0
            if ret <= -stop_pct:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits