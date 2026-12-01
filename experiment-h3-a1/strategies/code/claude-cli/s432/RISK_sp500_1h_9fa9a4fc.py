import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (15, 23, "int"),
    "exit_hour": (9, 17, "int"),
    "trend_len": (0, 250, "int"),
    "skip_weekend": (0, 1, "int"),
}


def indicators(df, entry_hour, exit_hour, trend_len, skip_weekend):
    close = df["close"]

    if trend_len and trend_len > 0:
        sma = close.rolling(window=trend_len, min_periods=trend_len).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    hours = df.index.hour
    dows = df.index.dayofweek  # 0=lunes ... 4=viernes

    is_entry_hour = pd.Series(hours == entry_hour, index=df.index)
    is_exit_hour = pd.Series(hours == exit_hour, index=df.index)
    is_last_session_of_week = pd.Series(dows == 4, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hour"] = hours
    out["dayofweek"] = dows
    out["is_entry_hour"] = is_entry_hour
    out["is_exit_hour"] = is_exit_hour
    out["is_friday"] = is_last_session_of_week
    out["above_trend"] = close > sma if trend_len and trend_len > 0 else pd.Series(True, index=df.index)
    return out


def generate_signals(df, entry_hour, exit_hour, trend_len, skip_weekend):
    close = df["close"]
    n = len(df)

    hours = df.index.hour
    dows = df.index.dayofweek

    is_entry_hour = hours == entry_hour
    is_exit_hour = hours == exit_hour
    is_friday = dows == 4

    if trend_len and trend_len > 0:
        sma = close.rolling(window=trend_len, min_periods=trend_len).mean()
        above_trend = close > sma
    else:
        above_trend = pd.Series(True, index=df.index)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_pos = -1

    entry_mask = is_entry_hour & above_trend.values
    if skip_weekend == 1:
        entry_mask = entry_mask & (~is_friday)

    for i in range(n):
        if not in_position:
            if entry_mask.iloc[i] if hasattr(entry_mask, "iloc") else entry_mask[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            is_exit_bar = is_exit_hour[i] if not hasattr(is_exit_hour, "iloc") else is_exit_hour[i]
            # Cerrar en la hora de salida objetivo, siempre después de la barra de entrada
            if i > entry_pos and is_exit_bar:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
            else:
                # Si ya cruzamos la hora de salida sin encontrarla exactamente
                # (p.ej. huecos de datos), cerramos en la primera barra de la
                # sesión siguiente que supere la hora de entrada original
                # usando la condición: cambia el dia y ya pasamos exit_hour.
                if i > entry_pos and df.index[i].date() != df.index[entry_pos].date():
                    # nuevo dia: si la hora actual ya es >= exit_hour o es la
                    # primera barra disponible tras la apertura, cerramos aqui
                    if hours[i] >= exit_hour:
                        exits.iloc[i] = True
                        in_position = False
                        entry_pos = -1

    return entries, exits