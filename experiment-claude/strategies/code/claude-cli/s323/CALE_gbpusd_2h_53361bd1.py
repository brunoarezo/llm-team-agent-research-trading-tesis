import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 2, "int"),      # 0=lunes, 1=martes, 2=miercoles (arranque de semana)
    "entry_hour": (0, 22, "int"),    # hora de la barra de entrada (se ajusta a la hora disponible mas cercana)
    "ma_n": (10, 60, "int"),         # periodo de la media movil de sesgo
    "hold_bars": (2, 20, "int"),     # barras de permanencia maxima
}


def _nearest_available_hour(df, target_hour):
    # El timeframe es 2h: las horas presentes en el indice pueden no incluir
    # exactamente target_hour (p.ej. si target_hour es impar). Se elige la
    # hora realmente presente en el indice mas cercana a la solicitada.
    available_hours = sorted(df.index.hour.unique().tolist())
    if len(available_hours) == 0:
        return target_hour
    closest = min(available_hours, key=lambda h: min(abs(h - target_hour), 24 - abs(h - target_hour)))
    return closest


def indicators(df, entry_dow, entry_hour, ma_n, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    resolved_hour = _nearest_available_hour(df, entry_hour)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["hour"] = hour
    out["below_ma"] = close < ma
    out["is_entry_dow"] = dow == entry_dow
    out["is_entry_hour"] = hour == resolved_hour
    return out


def generate_signals(df, entry_dow, entry_hour, ma_n, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    resolved_hour = _nearest_available_hour(df, entry_hour)

    below_ma = close < ma
    is_entry_dow = dow == entry_dow
    is_entry_hour = hour == resolved_hour

    entries = (is_entry_dow & is_entry_hour & below_ma).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()

    for start in entry_idx:
        deadline = min(start + hold_bars, n - 1)
        exit_pos = deadline
        for j in range(start + 1, deadline + 1):
            ma_j = ma_vals[j]
            if not np.isnan(ma_j) and close_vals[j] > ma_j:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits