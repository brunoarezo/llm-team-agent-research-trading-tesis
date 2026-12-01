import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, dia_entrada, ma_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (prev_high - prev_low),
            (prev_high - prev_close).abs(),
            (prev_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=20, min_periods=20).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    regime_ok = (close.shift(1) > ma.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr20"] = atr
    out["weekday"] = weekday.astype(float)
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df, dia_entrada, ma_n, hold_bars, stop_atr):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, dia_entrada, ma_n, hold_bars, stop_atr)
    ma = ind["ma"]
    atr = ind["atr20"]
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # Filtro de régimen: cierre del día hábil anterior por encima de su media móvil.
    # Se usa el cierre y la media desplazados una barra para evitar cualquier
    # información futura (todo calculado con barras ya cerradas antes de la entrada).
    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    regime_ok = prev_close > prev_ma

    is_target_day = weekday == dia_entrada

    raw_entry = is_target_day & regime_ok & prev_close.notna() & prev_ma.notna()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.values
    low_arr = low.values
    atr_arr = atr.values
    raw_entry_arr = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = -np.inf

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = (stop_atr > 0) and (low_arr[i] <= stop_price)
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = -np.inf
            continue

        if raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            atr_val = atr_arr[i]
            if stop_atr > 0 and not np.isnan(atr_val):
                stop_price = entry_price - stop_atr * atr_val
            else:
                stop_price = -np.inf

    # Si queda una posición abierta al final de la serie, se cierra en la última barra.
    if in_position:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s