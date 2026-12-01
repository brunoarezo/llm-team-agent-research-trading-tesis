import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.6, 2.0, "float"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, drop_pct, hold_bars):
    close = df["close"]

    # Hora del broker a partir del índice de tiempo
    hour = pd.Series(df.index.hour, index=df.index)

    # Retorno de las 6 barras de 4h que cierran el ciclo de 24h,
    # medido contra el cierre de contado anterior. Sin datos futuros:
    # close[t] actual vs close[t-6] cerrado.
    r24 = close / close.shift(6) - 1.0

    # Barra de referencia previa al ciclo caido (nivel objetivo de reversion)
    ref_level = close.shift(6)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["r24"] = r24
    out["ref_level"] = ref_level
    out["is_hour20"] = (hour == 20).astype(int)
    out["is_hour0"] = (hour == 0).astype(int)
    return out


def generate_signals(df, drop_pct, hold_bars):
    close = df["close"]
    n = len(df)

    hour = pd.Series(df.index.hour, index=df.index)
    r24 = close / close.shift(6) - 1.0
    ref_level = close.shift(6)

    is_hour20 = (hour == 20)
    is_hour0 = (hour == 0)

    threshold = -drop_pct / 100.0
    entry_signal = is_hour20 & (r24 <= threshold) & r24.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ref_vals = ref_level.values
    hour0_vals = is_hour0.values
    entry_idx = np.where(entry_signal.values)[0]

    in_position = False
    position_entry_i = -1
    position_ref = np.nan
    operable_count = 0

    i = 0
    # Recorremos barra por barra para manejar la unica posicion a la vez
    # y el diferimiento de salida en la barra de 00:00.
    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            # Contar barras operables transcurridas desde la entrada
            if not hour0_vals[i]:
                operable_count += 1

            reversion_hit = (not np.isnan(position_ref)) and (close_vals[i] >= position_ref)
            time_hit = operable_count >= hold_bars

            should_exit = reversion_hit or time_hit

            if should_exit:
                if hour0_vals[i]:
                    # Diferir la salida al cierre de la barra de 04:00
                    # (no hacemos nada esta barra; se vuelve a evaluar
                    # la condicion de salida en la siguiente barra,
                    # que ya se habra cumplido igualmente)
                    pass
                else:
                    exits.iloc[i] = True
                    in_position = False
                    position_entry_i = -1
                    position_ref = np.nan
                    operable_count = 0
            continue

        if not in_position and i in entry_set:
            entries.iloc[i] = True
            in_position = True
            position_entry_i = i
            position_ref = ref_vals[i]
            operable_count = 0

    return entries, exits