import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (3, 20, "int"),
    "depth": (0.1, 0.8, "float"),
    "target": (0.5, 1.5, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, w_level, depth, target, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # u_t: media de (high-low) sobre las w_level barras CERRADAS anteriores a t
    u = bar_range.rolling(window=w_level, min_periods=w_level).mean().shift(1)

    # level_t: minimo de low sobre esas mismas w_level barras cerradas anteriores
    level = low.rolling(window=w_level, min_periods=w_level).min().shift(1)

    # umbral de perforacion
    threshold = level - depth * u

    out = pd.DataFrame(index=df.index)
    out["u"] = u
    out["level"] = level
    out["threshold"] = threshold
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, w_level, depth, target, hold_max):
    ind = indicators(df, w_level, depth, target, hold_max)

    u = ind["u"]
    threshold = ind["threshold"]
    low = ind["low"]
    close = df["close"]

    n = len(df)
    hours = df.index.hour

    valid_u = u.notna() & (u > 0)
    raw_signal = valid_u & (low <= threshold)

    is_midnight = hours == 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    u_entry = 0.0
    bars_in_trade = 0

    raw_signal_vals = raw_signal.values
    is_midnight_vals = is_midnight
    close_vals = close.values
    u_vals = u.values
    threshold_vals = threshold.values
    low_vals = low.values
    valid_u_vals = valid_u.values

    for i in range(n):
        if not in_position:
            fire = False
            if raw_signal_vals[i]:
                if not is_midnight_vals[i]:
                    fire = True
                else:
                    # senal en barra de 00:00: se traslada a la siguiente barra (04:00)
                    # si la condicion sigue siendo cierta alli (evaluado en i+1 directamente)
                    pass

            # Caso: la barra anterior fue 00:00 con senal, verificar traslado aqui
            if (not fire) and i > 0 and is_midnight_vals[i - 1] and raw_signal_vals[i - 1]:
                # esta barra (i) es la siguiente a la de 00:00; comprobar si sigue siendo cierta
                if not is_midnight_vals[i] and valid_u_vals[i] and (low_vals[i] <= threshold_vals[i]):
                    fire = True

            if fire:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                u_entry = u_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            target_price = entry_price + target * u_entry
            stop_price = entry_price - 2.0 * u_entry

            hit_target = close_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            hit_time = bars_in_trade >= hold_max

            close_trade = hit_target or hit_stop or hit_time

            if close_trade:
                if is_midnight_vals[i]:
                    # trasladar liquidacion al cierre de la barra de 04:00 (siguiente)
                    if i + 1 < n:
                        exits.iloc[i + 1] = True
                        in_position = False
                        entry_price = 0.0
                        u_entry = 0.0
                        bars_in_trade = 0
                    else:
                        exits.iloc[i] = True
                        in_position = False
                        entry_price = 0.0
                        u_entry = 0.0
                        bars_in_trade = 0
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_price = 0.0
                    u_entry = 0.0
                    bars_in_trade = 0

    return entries, exits