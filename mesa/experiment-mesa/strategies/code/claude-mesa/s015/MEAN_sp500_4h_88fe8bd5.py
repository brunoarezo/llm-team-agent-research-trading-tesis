import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_lo": (0.15, 0.5, "float"),
    "f_tgt": (0.7, 1.8, "float"),
    "m_trail": (5, 20, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, q_lo, f_tgt, m_trail, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.date, index=df.index)

    rng = high - low
    q_level = low + q_lo * rng

    # Cierres de referencia de la jornada (hora 16 y hora 12), propagados
    # solo hacia adelante dentro de la misma jornada: no hay informacion futura.
    close_h16 = close.where(hour == 16)
    close_h12 = close.where(hour == 12)
    close_h16_day = close_h16.groupby(day).ffill()
    close_h12_day = close_h12.groupby(day).ffill()
    binary_cond = close_h16_day - close_h12_day

    # Minimo de los m_trail minimos anteriores (sin incluir la barra actual).
    trail_min = low.shift(1).rolling(window=m_trail, min_periods=m_trail).min()

    # Nivel de objetivo de referencia si la barra actual fuera la de entrada.
    target_level_ref = low + f_tgt * rng

    out = pd.DataFrame(
        {
            "hour": hour,
            "q_level": q_level,
            "close_h16_day": close_h16_day,
            "close_h12_day": close_h12_day,
            "binary_cond": binary_cond,
            "trail_min": trail_min,
            "target_level_ref": target_level_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, q_lo, f_tgt, m_trail, hold_max):
    ind = indicators(df, q_lo, f_tgt, m_trail, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()

    hour = ind["hour"].to_numpy()
    q_level = ind["q_level"].to_numpy()
    binary_cond = ind["binary_cond"].to_numpy()
    trail_min = ind["trail_min"].to_numpy()

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_high = np.nan
    pending_exit = False

    for i in range(n):
        if pending_exit:
            # La salida se decidio en la barra 00:00 (no operable); se ejecuta
            # al cierre de la barra siguiente.
            exits.iat[i] = True
            in_position = False
            entry_idx = -1
            entry_low = np.nan
            entry_high = np.nan
            pending_exit = False
            continue

        if in_position:
            bars_held = i - entry_idx

            target_hit = close[i] >= entry_low + f_tgt * (entry_high - entry_low)

            trail_ref = trail_min[i]
            trail_hit = (not np.isnan(trail_ref)) and (close[i] < trail_ref)

            hold_hit = bars_held >= hold_max

            if target_hit or trail_hit or hold_hit:
                if hour[i] == 0:
                    pending_exit = True
                else:
                    exits.iat[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_low = np.nan
                    entry_high = np.nan
            continue

        # Sin posicion abierta: solo se evalua entrada en la barra de hora 20.
        if hour[i] == 20:
            ql = q_level[i]
            bc = binary_cond[i]
            if not np.isnan(ql) and not np.isnan(bc):
                cond1 = close[i] <= ql
                cond2 = bc >= 0
                if cond1 and cond2:
                    entries.iat[i] = True
                    in_position = True
                    entry_idx = i
                    entry_low = low[i]
                    entry_high = high[i]

    return entries, exits