import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_pct": (0.5, 3.0, "float"),
    "act_pct_min": (40.0, 90.0, "float"),
    "hold_bars": (1, 4, "int"),
    "stop_pct": (0.8, 3.0, "float"),
}


def _day_open(df):
    day = df.index.normalize()
    first_open = df["open"].groupby(day).transform("first")
    return first_open, day


def _activity(df):
    # Actividad de tics de la barra: usamos el volumen como proxy de actividad.
    return df["volume"]


def indicators(df, drop_pct, act_pct_min, hold_bars, stop_pct):
    first_open, day = _day_open(df)

    # Rendimiento intradía acumulado hasta la barra actual (close actual / open primera barra del día) en %
    day_return_pct = (df["close"] / first_open - 1.0) * 100.0

    # Actividad de la barra (volumen) y su percentil respecto a las últimas 60 sesiones,
    # calculado solo con información pasada (sin la barra actual incluida en la ventana de referencia,
    # pero la barra actual sí se compara contra esa referencia histórica).
    activity = _activity(df)

    bars_per_day = df.groupby(day).size()
    # número de barras por sesión, usado para armar ventana de 60 sesiones en barras
    typical_bars = int(bars_per_day.median()) if len(bars_per_day) > 0 else 1
    typical_bars = max(typical_bars, 1)
    window = max(typical_bars * 60, 60)

    # Percentil histórico de la actividad actual respecto a la ventana pasada (shift(1) evita incluir la barra actual)
    def pct_rank(x):
        if len(x) < 2:
            return np.nan
        last = x[-1]
        hist = x[:-1]
        return (hist < last).sum() / len(hist) * 100.0

    activity_pctile = activity.rolling(window=window + 1, min_periods=20).apply(pct_rank, raw=True)

    # Posición de la barra dentro del día (0 = primera barra, n-1 = última)
    bar_pos_in_day = df.groupby(day).cumcount()
    bars_in_day = df.groupby(day)["close"].transform("size")
    is_second_to_last = (bar_pos_in_day == (bars_in_day - 2))

    out = pd.DataFrame(index=df.index)
    out["day_return_pct"] = day_return_pct
    out["activity"] = activity
    out["activity_pctile"] = activity_pctile
    out["is_second_to_last_bar"] = is_second_to_last.astype(float)
    out["bar_pos_in_day"] = bar_pos_in_day.astype(float)
    out["bars_in_day"] = bars_in_day.astype(float)
    return out


def generate_signals(df, drop_pct, act_pct_min, hold_bars, stop_pct):
    ind = indicators(df, drop_pct, act_pct_min, hold_bars, stop_pct)

    entries = (
        ind["is_second_to_last_bar"].astype(bool)
        & (ind["day_return_pct"] < -drop_pct)
        & (ind["activity_pctile"] >= act_pct_min)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_price = pd.Series(np.nan, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()

    for i in entry_idx:
        ep = close[i]
        target = min(i + hold_bars, n - 1)
        stop_level = ep * (1.0 - stop_pct / 100.0)

        exit_j = target
        for j in range(i + 1, min(target, n - 1) + 1):
            if close[j] <= stop_level:
                exit_j = j
                break

        exits.iloc[exit_j] = True

    return entries, exits