import pandas as pd
import numpy as np

PARAM_SPACE = {
    "brk_mult": (0.05, 0.40, "float"),
    "hold_bars": (4, 20, "int"),
}


def _tokyo_block_levels(df):
    """Calcula AH/AL/AR del bloque de Tokio (barras cerradas de 02:00, 04:00,
    06:00) para cada jornada de broker, asignado solo a las barras de 08:00 y
    10:00 de esa misma jornada. Usa unicamente datos ya cerrados."""
    idx = df.index
    hours = idx.hour

    # jornada de broker: arranca a las 00:00
    day = idx.normalize()

    is_tokyo = hours.isin([2, 4, 6])

    tmp = pd.DataFrame({
        "day": day,
        "high": df["high"].values,
        "low": df["low"].values,
        "is_tokyo": is_tokyo,
    }, index=idx)

    tokyo_high = tmp["high"].where(tmp["is_tokyo"])
    tokyo_low = tmp["low"].where(tmp["is_tokyo"])

    grp_high = tokyo_high.groupby(tmp["day"]).cummax()
    grp_low = tokyo_low.groupby(tmp["day"]).cummin()

    # propagar ultimo valor conocido dentro de cada jornada (forward fill),
    # nunca hacia atras: en el momento de evaluar 08:00/10:00 ya paso 06:00
    grp_high = grp_high.groupby(tmp["day"]).ffill()
    grp_low = grp_low.groupby(tmp["day"]).ffill()

    # exigir que las TRES barras (02,04,06) ya esten cerradas: contar cuantas
    # barras tokyo acumuladas hay hasta el momento
    tokyo_count = tmp["is_tokyo"].astype(int).groupby(tmp["day"]).cumsum()
    tokyo_count = tokyo_count.groupby(tmp["day"]).ffill()

    AH = grp_high.where(tokyo_count >= 3)
    AL = grp_low.where(tokyo_count >= 3)
    AR = AH - AL

    return AH, AL, AR


def indicators(df, brk_mult, hold_bars):
    hours = df.index.hour
    AH, AL, AR = _tokyo_block_levels(df)

    eval_window = hours.isin([8, 10])
    threshold = AH + brk_mult * AR

    out = pd.DataFrame(index=df.index)
    out["asia_high"] = AH
    out["asia_low"] = AL
    out["asia_range"] = AR
    out["breakout_threshold"] = threshold
    out["is_eval_bar"] = eval_window
    out["close"] = df["close"]
    return out


def generate_signals(df, brk_mult, hold_bars):
    close = df["close"]
    hours = df.index.hour
    day = df.index.normalize()

    AH, AL, AR = _tokyo_block_levels(df)
    threshold = AH + brk_mult * AR

    eval_window = hours.isin([8, 10])
    valid_range = AR > 0

    raw_breakout = eval_window & valid_range & (close > threshold)

    n = len(df)
    entries = pd.Series(False, index=df.index)

    day_vals = day.values
    raw_vals = raw_breakout.values
    taken_today = {}

    entry_positions = []
    for i in range(n):
        if not raw_vals[i]:
            continue
        d = day_vals[i]
        if taken_today.get(d, False):
            continue
        entries.iloc[i] = True
        taken_today[d] = True
        entry_positions.append(i)

    AH_vals = AH.values
    close_vals = close.values
    hour_vals = hours.values

    exits = pd.Series(False, index=df.index)

    for entry_i in entry_positions:
        ah_level = AH_vals[entry_i]
        held = 0
        j = entry_i + 1
        exit_set = False
        while j < n:
            # la ruptura se devuelve dentro del rango: falsacion de la tesis
            if not np.isnan(ah_level) and close_vals[j] < ah_level:
                if hour_vals[j] == 0:
                    # diferir salida a la barra de 02:00 siguiente; esta
                    # barra de 00:00 no cuenta como tenencia ni dispara aqui
                    j += 1
                    continue
                exits.iloc[j] = True
                exit_set = True
                break

            if hour_vals[j] == 0:
                # barra de 00:00 nunca cuenta como tenencia, no se evalua
                # tiempo de ciclo en ella y nunca se sale en ella
                j += 1
                continue

            held += 1
            if held >= hold_bars:
                exits.iloc[j] = True
                exit_set = True
                break

            j += 1

        if not exit_set and j < n:
            pass  # se quedo sin barras; no se fuerza salida fuera de datos

    return entries, exits