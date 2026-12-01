import pandas as pd
import numpy as np

PARAM_SPACE = {
    "brk_mult": (0.05, 1.0, "float"),
    "hold_bars": (2, 12, "int"),
}

# Horas de broker (NY desplazado), constantes de la tesis, no parametros libres.
_ASIA_HOURS = (2, 4, 6)
_ENTRY_HOURS = (8, 10)


def indicators(df, brk_mult, hold_bars):
    """
    Calcula, de forma estrictamente causal, el rango del bloque de Tokio
    (horas de broker 02:00/04:00/06:00) y el nivel de ruptura derivado.

    Para cada barra se usa unicamente el maximo/minimo acumulado de las
    barras asiaticas YA CERRADAS del mismo dia de broker (cummax/cummin
    por grupo de dia), seguido de un forward-fill restringido al mismo
    dia. Ninguna de las dos operaciones mira hacia adelante: en la barra
    de las 06:00 el valor queda fijo (ya se vieron las tres barras) y ese
    mismo valor es el que se arrastra hacia las barras de las 08:00 y
    10:00 vía ffill dentro del dia.
    """
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    day = idx.normalize()

    is_asia = hour.isin(_ASIA_HOURS)

    high_asia_only = df["high"].where(is_asia)
    low_asia_only = df["low"].where(is_asia)

    # cummax/cummin causal dentro de cada dia (solo ve pasado y presente)
    asia_high_running = high_asia_only.groupby(day).cummax()
    asia_low_running = low_asia_only.groupby(day).cummin()

    # Forward-fill restringido al mismo dia: propaga el ultimo valor
    # conocido (fijado en la barra de 06:00) hacia las barras siguientes
    # del mismo dia, sin tocar nunca datos de dias futuros ni barras
    # posteriores a la actual.
    asia_high = asia_high_running.groupby(day).ffill()
    asia_low = asia_low_running.groupby(day).ffill()

    asia_range = asia_high - asia_low
    breakout_level = asia_high + brk_mult * asia_range

    out = pd.DataFrame(index=idx)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["asia_range"] = asia_range
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, brk_mult, hold_bars):
    ind = indicators(df, brk_mult, hold_bars)

    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    is_entry_hour = pd.Series(hour, index=idx).isin(_ENTRY_HOURS)
    valid_range = ind["asia_range"] > 0
    raw_signal = (
        is_entry_hour
        & valid_range
        & (df["close"] > ind["breakout_level"])
    ).values

    close = df["close"].values
    ah = ind["asia_high"].values
    hours = hour.values
    days = day.values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_ah = np.nan
    pending_exit = False
    day_entered = {}

    for i in range(n):
        if in_position:
            bars_held += 1
            natural_exit = (close[i] < entry_ah) or (bars_held >= hold_bars)
            want_exit = pending_exit or natural_exit
            if want_exit:
                if hours[i] == 0:
                    # Nunca se sale en la barra de las 00:00 del broker:
                    # se difiere al cierre de la siguiente barra (02:00).
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
                    entry_ah = np.nan
                    pending_exit = False
        else:
            pending_exit = False
            if raw_signal[i]:
                d = days[i]
                if not day_entered.get(d, False):
                    entries[i] = True
                    in_position = True
                    bars_held = 0
                    entry_ah = ah[i]
                    day_entered[d] = True

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits