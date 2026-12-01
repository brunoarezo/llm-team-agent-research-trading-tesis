import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_filtro": (20, 120, "int"),
    "n_hold": (2, 12, "int"),
    "k_stop": (0.5, 4.0, "float"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, n_filtro, n_hold, k_stop, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_filtro = close.rolling(n_filtro, min_periods=n_filtro).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma_filtro
    out["atr"] = atr
    out["dow"] = dow
    out["trend_ok"] = close > sma_filtro
    return out


def generate_signals(df, n_filtro, n_hold, k_stop, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n_filtro, n_hold, k_stop, atr_period)
    sma_filtro = ind["sma_filtro"]
    atr = ind["atr"]
    dow = ind["dow"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_target_day = dow.isin([1, 2])  # martes=1, miercoles=2
    trend_ok = close > sma_filtro
    raw_entry = (is_target_day & trend_ok).fillna(False)

    # Nota: la idea original pide la "última barra 4h del día", pero al no
    # disponer de una marca fiable de fin de sesión en el contrato (solo
    # OHLCV), se opera en cualquier barra de 4h cuyo día de semana sea
    # martes o miércoles, respetando estrictamente el requisito de "no usar
    # información futura" (nada de mirar la última barra conocida del día,
    # lo que requeriría ver hacia adelante).
    entry_low = np.full(n, np.nan)
    entry_atr = np.full(n, np.nan)
    in_position = False
    bars_since_entry = 0
    entry_idx = -1

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_level = entry_low[entry_idx] - k_stop * entry_atr[entry_idx]
            time_exit = bars_since_entry >= n_hold
            stop_exit = (not np.isnan(stop_level)) and close_arr[i] < stop_level
            if time_exit or stop_exit:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                entry_idx = -1
                continue

        if not in_position and raw_entry_arr[i] and not np.isnan(atr_arr[i]):
            entries_arr[i] = True
            in_position = True
            bars_since_entry = 0
            entry_idx = i
            entry_low[i] = low_arr[i]
            entry_atr[i] = atr_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits