import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_min": (0.2, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "sem_max": (0.01, 0.15, "float"),
    "hold_bars": (2, 48, "int"),
}


def indicators(df, gap_min, atr_n, sem_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- ATR causal (solo usa barras pasadas y la actual) ---
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # --- deteccion del hueco de fin de semana (reapertura del domingo) ---
    # Umbral estructural fijo (no es un parametro de trading, solo detecta
    # el cierre de mercado de fin de semana en barras horarias).
    reopen_gap_hours = 20.0
    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    reopen = (time_diff_hours > reopen_gap_hours).fillna(False)

    # c_v: cierre semanal (ultimo cierre del viernes), medido en la barra
    # de reapertura como el cierre de la barra inmediatamente anterior.
    c_v = prev_close

    # ATR "medido al cierre del viernes": el valor de ATR en la barra
    # anterior (la ultima barra cerrada del viernes).
    atr_friday = atr.shift(1)

    # tamano del hueco bajista en unidades de ATR (positivo = hueco bajista)
    gap_atr = (c_v - close) / atr_friday

    # --- retorno de la semana que acaba de cerrar ---
    # fri_close solo tiene valor en las barras de reapertura (c_v de esa
    # semana); se propaga hacia adelante (ffill), lo cual es causal porque
    # solo arrastra valores ya conocidos en el pasado.
    fri_close = pd.Series(np.nan, index=df.index)
    fri_close[reopen] = c_v[reopen]
    last_weekly_close = fri_close.ffill()
    # en la propia barra de reapertura, last_weekly_close = c_v (semana que
    # acaba de cerrar); last_weekly_close.shift(1) = cierre del viernes de
    # la semana anterior a esa (conocido antes de la barra de reapertura).
    weekly_return = last_weekly_close / last_weekly_close.shift(1) - 1.0

    gap_ok = (gap_atr > gap_min).astype(int)
    week_ok = (weekly_return > -sem_max).astype(int)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["time_gap_hours"] = time_diff_hours
    out["reopen"] = reopen.astype(int)
    out["c_v"] = c_v
    out["gap_atr"] = gap_atr
    out["weekly_return"] = weekly_return
    out["gap_ok"] = gap_ok
    out["week_ok"] = week_ok
    return out


def generate_signals(df, gap_min, atr_n, sem_max, hold_bars):
    ind = indicators(df, gap_min, atr_n, sem_max, hold_bars)

    reopen = ind["reopen"].astype(bool)
    gap_condition = ind["gap_atr"] > gap_min
    week_condition = ind["weekly_return"] > -sem_max

    entries_raw = (reopen & gap_condition & week_condition).fillna(False)
    entries_raw = entries_raw.to_numpy()

    close = df["close"].to_numpy()
    c_v = ind["c_v"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    level = np.nan
    target_exit = -1

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                level = c_v[i]
                target_exit = min(i + hold_bars, n - 1)
        else:
            if close[i] >= level or i >= target_exit:
                exits[i] = True
                in_position = False
                level = np.nan
                target_exit = -1

    if in_position:
        exits[-1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits