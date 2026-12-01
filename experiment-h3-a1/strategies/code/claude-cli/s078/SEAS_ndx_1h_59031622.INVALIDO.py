import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (18, 22, "int"),     # hora UTC aproximada del cierre semanal EEUU (16:00 ET)
    "hora_apertura": (12, 15, "int"),   # hora UTC aproximada de la reapertura EEUU (9:30 ET)
    "umbral_fuerza": (0.5, 3.5, "float"),  # tope de la semana en desviaciones típicas
    "vol_n": (4, 30, "int"),            # semanas usadas para la volatilidad de referencia
    "hold_max": (24, 120, "int"),       # barras máximas de tenencia si no hay barra de apertura del lunes
}


def _weekly_return_and_zscore(df, hora_cierre, umbral_fuerza, vol_n):
    idx = df.index
    is_friday_close = (idx.dayofweek == 4) & (idx.hour == hora_cierre)

    # precio de cierre en cada barra "viernes-cierre", NaN en el resto
    friday_marker = df["close"].where(is_friday_close)

    # último cierre de viernes ANTERIOR al actual, propagado solo con datos pasados
    prev_friday_close = friday_marker.shift(1).ffill()

    weekly_return = df["close"] / prev_friday_close - 1.0

    # serie compacta de retornos semanales, solo en las barras de cierre de viernes
    friday_returns = weekly_return.where(is_friday_close)

    # desviación típica de las vol_n semanas PREVIAS (excluye la semana en curso)
    min_p = max(3, vol_n // 2)
    rolling_std = friday_returns.shift(1).rolling(vol_n, min_periods=min_p).std()

    zscore = weekly_return / rolling_std

    return is_friday_close, weekly_return, rolling_std, zscore


def indicators(df, hora_cierre, hora_apertura, umbral_fuerza, vol_n, hold_max):
    idx = df.index
    is_friday_close, weekly_return, rolling_std, zscore = _weekly_return_and_zscore(
        df, hora_cierre, umbral_fuerza, vol_n
    )
    is_monday_open = ((idx.dayofweek == 0) & (idx.hour == hora_apertura)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["weekly_return"] = weekly_return
    out["vol_n_std"] = rolling_std
    out["weekly_zscore"] = zscore
    out["is_friday_close"] = is_friday_close.astype(float)
    out["is_monday_open"] = is_monday_open
    out["umbral_fuerza"] = umbral_fuerza
    return out


def generate_signals(df, hora_cierre, hora_apertura, umbral_fuerza, vol_n, hold_max):
    idx = df.index
    is_friday_close, weekly_return, rolling_std, zscore = _weekly_return_and_zscore(
        df, hora_cierre, umbral_fuerza, vol_n
    )
    is_monday_open = (idx.dayofweek == 0) & (idx.hour == hora_apertura)

    valid_filter = zscore.notna() & (rolling_std > 0)
    raw_entry = (is_friday_close & valid_filter & (zscore <= umbral_fuerza)).to_numpy()
    raw_exit_natural = is_monday_open.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_natural[i]:
                exits[i] = True
                in_position = False
            elif bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits