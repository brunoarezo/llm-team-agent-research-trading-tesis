import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (6, 12, "int"),
    "dd_max": (0.2, 0.45, "float"),
}

def indicators(df, n, dd_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # ATR_pre: ATR(14) evaluado en t-n, estrictamente anterior a la ventana [t-n+1, t]
    atr_pre = atr14.shift(n)

    # maxdd: máxima caída pico-a-valle de los CIERRES dentro de la ventana de n barras
    # que terminan en t. Usamos solo información hasta t (sin mirar al futuro):
    # para cada punto de la ventana, el "pico" es el máximo acumulado desde el
    # inicio de la ventana hasta ese punto, y la caída es pico - close en ese punto.
    roll_max_in_window = close.rolling(n).apply(
        lambda s: pd.Series(s).cummax().iloc[-1] if False else np.nan, raw=False
    )
    # Implementación directa y vectorizable del maxdd pico-a-valle dentro de la ventana:
    def _window_maxdd(window):
        arr = np.asarray(window, dtype=float)
        running_max = np.maximum.accumulate(arr)
        dd = running_max - arr
        return dd.max()

    maxdd = close.rolling(n).apply(_window_maxdd, raw=True)

    # close[t-n]: cierre al inicio de la ventana (n barras atrás)
    close_shift_n = close.shift(n)

    # Umbral de la regla discriminante
    dd_threshold = dd_max * atr_pre * math.sqrt(n / 8.0)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["atr_pre"] = atr_pre
    out["maxdd"] = maxdd
    out["close_shift_n"] = close_shift_n
    out["dd_threshold"] = dd_threshold
    return out


def generate_signals(df, n, dd_max):
    close = df["close"]
    ind = indicators(df, n, dd_max)

    atr_pre = ind["atr_pre"]
    maxdd = ind["maxdd"]
    close_shift_n = ind["close_shift_n"]
    dd_threshold = ind["dd_threshold"]

    valid = atr_pre.notna() & maxdd.notna() & close_shift_n.notna()

    # Disparador de avance: close[t] > close[t-n]
    advance_trigger = close > close_shift_n

    # Eje discriminante: maxdd <= dd_max * ATR_pre * sqrt(n/8)
    path_filter = maxdd <= dd_threshold

    entries = valid & advance_trigger & path_filter

    # Salidas: tope de tenencia fijo de 6 barras (constante, no optimizable)
    HOLD_BARS = 6
    # Stop fijo de 2.0 * ATR_pre respecto al precio de entrada (constante, no optimizable)
    STOP_MULT = 2.0

    n_rows = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_pre_arr = atr_pre.to_numpy()

    exits_arr = np.zeros(n_rows, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr_pre = np.nan
    bars_in_trade = 0

    for i in range(n_rows):
        if in_position:
            bars_in_trade += 1
            hit_time_stop = bars_in_trade >= HOLD_BARS
            hit_price_stop = (
                not np.isnan(entry_atr_pre)
                and close_arr[i] < (entry_price - STOP_MULT * entry_atr_pre)
            )
            if hit_time_stop or hit_price_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr_pre = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr_pre = atr_pre_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    # Evitar entradas mientras ya hay posición abierta: recalculamos entries
    # de forma consistente con la simulación de arriba (una sola posición a la vez).
    entries_final_arr = np.zeros(n_rows, dtype=bool)
    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    entry_atr_pre = np.nan

    for i in range(n_rows):
        if in_position:
            bars_in_trade += 1
            hit_time_stop = bars_in_trade >= HOLD_BARS
            hit_price_stop = (
                not np.isnan(entry_atr_pre)
                and close_arr[i] < (entry_price - STOP_MULT * entry_atr_pre)
            )
            if hit_time_stop or hit_price_stop:
                in_position = False
                entry_price = np.nan
                entry_atr_pre = np.nan
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            entries_final_arr[i] = True
            in_position = True
            entry_price = close_arr[i]
            entry_atr_pre = atr_pre_arr[i]
            bars_in_trade = 0

    entries_final = pd.Series(entries_final_arr, index=df.index)

    return entries_final, exits