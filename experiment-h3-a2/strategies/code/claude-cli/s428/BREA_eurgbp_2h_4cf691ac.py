import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_rango": (2, 6, "int"),
    "hora_londres": (4, 12, "int"),
    "hold_barras": (1, 6, "int"),
}


def indicators(df, barras_rango, hora_londres, hold_barras):
    high = df["high"]
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)
    day = df.index.normalize()

    # Bloque nocturno: barras cuya hora de apertura es anterior a hora_londres.
    overnight_mask = hour < hora_londres
    high_overnight = high.where(overnight_mask)

    def _roll_max(s):
        return s.rolling(window=barras_rango, min_periods=barras_rango).max()

    # Maximo de las ultimas barras_rango barras nocturnas, calculado solo con
    # barras ya cerradas (rolling hacia atras dentro de cada dia).
    rango_max_overnight = high_overnight.groupby(day).transform(_roll_max)

    # Se propaga hacia adelante (en el tiempo) el ultimo valor nocturno
    # valido para que quede fijo durante el bloque de Londres del mismo dia.
    rango_max = rango_max_overnight.groupby(day).ffill()

    out = pd.DataFrame(index=df.index)
    out["rango_max"] = rango_max
    out["overnight_mask"] = overnight_mask.astype(float)
    out["close"] = close
    return out


def generate_signals(df, barras_rango, hora_londres, hold_barras):
    ind = indicators(df, barras_rango, hora_londres, hold_barras)
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)
    day = df.index.normalize()

    rango_max = ind["rango_max"]
    london_mask = hour >= hora_londres

    # Ruptura: primera barra del bloque de Londres cuyo CIERRE supera el
    # rango nocturno fijado.
    breakout = london_mask & rango_max.notna() & (close > rango_max)

    cum = breakout.groupby(day).cumsum()
    prior_count = cum - breakout.astype(int)
    entries = breakout & (prior_count == 0)  # solo una entrada por dia

    # Posicion ordinal de cada barra dentro de su dia (0, 1, 2, ...).
    pos_in_day = df.groupby(day).cumcount()

    entry_pos = pos_in_day.where(entries)
    entry_pos_ff = entry_pos.groupby(day).ffill()

    has_entry = entry_pos_ff.notna()
    bars_since_entry = pos_in_day - entry_pos_ff

    day_size = pos_in_day.groupby(day).transform("size")
    last_bar_of_day = pos_in_day == (day_size - 1)

    # Salida por tiempo: hold_barras barras despues de la entrada.
    timed_exit = has_entry & (bars_since_entry == hold_barras)
    # Salida por invalidacion: el cierre vuelve por debajo del rango.
    invalidation_exit = has_entry & (bars_since_entry >= 1) & (close < rango_max)
    # Salida forzada de fin de dia (no se arrastra a la madrugada siguiente).
    eod_exit = has_entry & (bars_since_entry >= 1) & last_bar_of_day

    exits = timed_exit | invalidation_exit | eod_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits