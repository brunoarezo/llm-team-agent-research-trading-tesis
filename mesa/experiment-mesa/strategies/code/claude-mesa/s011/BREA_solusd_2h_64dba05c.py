import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_entry": (12, 30, "int"),
    "hold_max": (16, 40, "int"),
}

# Constantes fijadas en el texto (no son parametros del optimizador)
TRAIL_ATR_MULT = 3.0
ATR_WINDOW = 14


def _atr(df, window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    return atr


def indicators(df, w_entry, hold_max):
    high = df["high"]
    close = df["close"]

    # Techo de ruptura: maximo de high sobre w_entry barras CERRADAS previas
    rolling_high_prev = high.shift(1).rolling(window=w_entry, min_periods=w_entry).max()

    atr14 = _atr(df, ATR_WINDOW)

    out = pd.DataFrame(index=df.index)
    out["rolling_high_prev"] = rolling_high_prev
    out["atr14"] = atr14
    out["close"] = close
    out["is_midnight"] = df.index.hour == 0
    return out


def generate_signals(df, w_entry, hold_max):
    close = df["close"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, w_entry, hold_max)
    rolling_high_prev = ind["rolling_high_prev"]
    atr14 = ind["atr14"]
    is_midnight = ind["is_midnight"].values

    close_vals = close.values
    high_vals = high.values
    rh_vals = rolling_high_prev.values
    atr_vals = atr14.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_atr = np.nan
    entry_price = np.nan
    max_close_since_entry = np.nan
    bars_since_entry = 0

    # Condicion cruda de ruptura evaluada barra a barra (sin ejecutar en 00:00)
    breakout_cond = (~np.isnan(rh_vals)) & (close_vals > rh_vals)

    for t in range(n):
        if not in_position:
            if breakout_cond[t] and not np.isnan(atr_vals[t]):
                if not is_midnight[t]:
                    # Entrada normal al cierre de t
                    entries[t] = True
                    in_position = True
                    entry_atr = atr_vals[t]
                    entry_price = close_vals[t]
                    max_close_since_entry = close_vals[t]
                    bars_since_entry = 0
                else:
                    # t es barra de 00:00: se traslada a la siguiente barra de 02:00
                    # solo si la condicion sigue siendo cierta alli.
                    if t + 1 < n and not is_midnight[t + 1]:
                        if (
                            not np.isnan(rh_vals[t + 1])
                            and close_vals[t + 1] > rh_vals[t + 1]
                            and not np.isnan(atr_vals[t + 1])
                        ):
                            entries[t + 1] = True
                            in_position = True
                            entry_atr = atr_vals[t + 1]
                            entry_price = close_vals[t + 1]
                            max_close_since_entry = close_vals[t + 1]
                            bars_since_entry = 0
                            # saltar el procesamiento de t+1 en la siguiente iteracion
                            # (no hay salida posible en la misma barra de entrada)
        else:
            bars_since_entry += 1
            if close_vals[t] > max_close_since_entry:
                max_close_since_entry = close_vals[t]

            trail_level = max_close_since_entry - TRAIL_ATR_MULT * entry_atr
            flat_level = entry_price - TRAIL_ATR_MULT * entry_atr
            made_new_high = close_vals[t] >= max_close_since_entry

            cond_a = close_vals[t] <= trail_level
            cond_b = bars_since_entry >= hold_max
            cond_c = (not made_new_high) and (close_vals[t] <= flat_level)

            should_exit = cond_a or cond_b or cond_c

            if should_exit:
                if not is_midnight[t]:
                    exits[t] = True
                    in_position = False
                    entry_atr = np.nan
                    entry_price = np.nan
                    max_close_since_entry = np.nan
                    bars_since_entry = 0
                else:
                    # se posterga la liquidacion a la siguiente barra de 02:00
                    if t + 1 < n and not is_midnight[t + 1]:
                        exits[t + 1] = True
                        in_position = False
                        entry_atr = np.nan
                        entry_price = np.nan
                        max_close_since_entry = np.nan
                        bars_since_entry = 0
                    # si t+1 tampoco existe o es invalido, se mantiene abierta
                    # y se reevaluara en barras siguientes (no deberia ocurrir
                    # con datos horarios regulares de 2h)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s