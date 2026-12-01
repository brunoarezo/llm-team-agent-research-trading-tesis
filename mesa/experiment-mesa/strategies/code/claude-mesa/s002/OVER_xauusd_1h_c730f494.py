import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pos_cierre_max": (0.20, 0.80, "float"),
    "act_min": (0.80, 1.60, "float"),
    "hold_barras": (1, 6, "int"),
}


def indicators(df, pos_cierre_max, act_min, hold_barras):
    """Valores continuos intermedios (sin usar informacion futura)."""
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = (high - low).replace(0.0, np.nan)
    pos_cierre = (close - low) / rng

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # Mediana del volume de la MISMA hora del dia en los 20 dias habiles
    # previos: rolling dentro de cada grupo-hora, excluyendo la barra actual
    # con shift(1) (uso de pasado, no de futuro).
    vol_median_hora = volume.groupby(hour).transform(
        lambda s: s.rolling(window=20, min_periods=10).median().shift(1)
    )

    vol_ratio = volume / vol_median_hora

    is_bearish = (close < open_).astype(float)
    is_friday = (weekday == 4).astype(float)
    is_hour22 = (hour == 22).astype(float)

    cumple_pos_cierre = (pos_cierre <= pos_cierre_max).astype(float)
    cumple_actividad = (vol_ratio >= act_min).astype(float)

    out = pd.DataFrame(
        {
            "pos_cierre": pos_cierre,
            "vol_median_hora": vol_median_hora,
            "vol_ratio": vol_ratio,
            "is_bearish": is_bearish,
            "is_friday": is_friday,
            "is_hour22": is_hour22,
            "cumple_pos_cierre": cumple_pos_cierre,
            "cumple_actividad": cumple_actividad,
            "hold_barras_param": float(hold_barras),
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_cierre_max, act_min, hold_barras):
    ind = indicators(df, pos_cierre_max, act_min, hold_barras)

    n = len(df)
    close = df["close"].to_numpy(dtype=float, copy=True)
    high = df["high"].to_numpy(dtype=float, copy=True)

    hour = df.index.hour
    weekday = df.index.dayofweek

    pos_cierre = ind["pos_cierre"].to_numpy(dtype=float, copy=True)
    vol_ratio = ind["vol_ratio"].to_numpy(dtype=float, copy=True)
    is_bearish = ind["is_bearish"].to_numpy(dtype=float, copy=True)

    candidate = np.zeros(n, dtype=bool)
    for i in range(n):
        if hour[i] != 22:
            continue
        if weekday[i] == 4:
            continue
        if not (is_bearish[i] > 0.5):
            continue
        pc = pos_cierre[i]
        vr = vol_ratio[i]
        if np.isnan(pc) or np.isnan(vr):
            continue
        if pc <= pos_cierre_max and vr >= act_min:
            candidate[i] = True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hb = int(hold_barras)
    in_position = False
    entry_idx = -1
    signal_high = np.nan

    i = 0
    while i < n:
        if not in_position:
            if candidate[i] and (i + 1) < n:
                entry_idx = i + 1
                entries[entry_idx] = True
                signal_high = high[i]
                in_position = True
                i = entry_idx
                continue
        else:
            j = i
            mech_exit = close[j] > signal_high
            time_exit = (j - entry_idx) >= hb
            if mech_exit or time_exit:
                if (j + 1) < n:
                    exits[j + 1] = True
                    in_position = False
                    i = j + 1
                    continue
                else:
                    # fin de datos: no hay barra siguiente para cerrar
                    in_position = False
                    i = j + 1
                    continue
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits