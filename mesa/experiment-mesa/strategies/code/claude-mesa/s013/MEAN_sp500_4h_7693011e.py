import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_pct": (1.0, 2.5, "float"),
    "hold_bars": (3, 6, "int"),
}


def indicators(df, drop_pct, hold_bars):
    hour = df.index.hour
    close = df["close"]

    # Retorno de 24h (6 barras de 4h) contra el cierre de hace 24h,
    # calculado solo donde tiene sentido (no usa info futura: shift positivo).
    ref_close = close.shift(6)
    r24 = close / ref_close - 1.0

    is_hour20 = pd.Series(hour == 20, index=df.index)
    is_hour0 = pd.Series(hour == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["r24"] = r24
    out["ref_close"] = ref_close
    out["is_hour20"] = is_hour20.astype(float)
    out["is_hour0"] = is_hour0.astype(float)
    out["drop_threshold"] = -drop_pct / 100.0
    return out


def generate_signals(df, drop_pct, hold_bars):
    close = df["close"]
    n = len(df)
    hour = df.index.hour

    ref_close = close.shift(6)
    r24 = close / ref_close - 1.0

    is_hour20 = (hour == 20)
    is_hour0 = (hour == 0)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    threshold = -drop_pct / 100.0

    in_position = False
    entry_idx = None
    target_price = None
    operable_count = 0

    close_vals = close.values
    r24_vals = r24.values
    ref_vals = ref_close.values

    for i in range(n):
        if not in_position:
            # Evaluar entrada solo en barras de hora 20, nunca en hora 0.
            if is_hour20[i] and not is_hour0[i]:
                r = r24_vals[i]
                if not math.isnan(r) and r <= threshold:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    target_price = ref_vals[i]
                    operable_count = 0
            continue

        # Estamos en posicion: evaluar si esta barra es operable para salida.
        if is_hour0[i]:
            # No se puede operar en la barra de hora 0: se difiere, no cuenta.
            continue

        operable_count += 1

        reverted = (not math.isnan(target_price)) and (close_vals[i] >= target_price)
        time_up = operable_count >= hold_bars

        if reverted or time_up:
            exits.iloc[i] = True
            in_position = False
            entry_idx = None
            target_price = None
            operable_count = 0

    return entries, exits