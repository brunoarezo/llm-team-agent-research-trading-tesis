import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "v": (1.5, 6.0, "float"),   # umbral de volumen relativo (múltiplo de la mediana de 200 barras)
    "d": (0.5, 4.0, "float"),   # caída mínima del cierre, en desv. típicas de los retornos de 100 barras
    "t": (4, 48, "int"),        # nº máximo de barras de 30min en posición (salida por tiempo)
    "s": (0.5, 4.0, "float"),   # desv. típicas adicionales por debajo del precio de entrada (stop)
}

# Ventana horaria de exclusión: dos horas tras la apertura de Londres (asumiendo timestamps en UTC,
# apertura ~08:00 UTC). No es un parámetro libre: es una regla estructural de la idea.
_LONDON_OPEN_HOUR = 8
_LONDON_EXCLUSION_HOURS = {8, 9}  # 08:00-09:59 -> cubre las dos horas siguientes a la apertura


def indicators(df, v, d, t, s):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Volumen relativo respecto a la mediana de las últimas 200 barras (sin incluir información futura)
    volume_median_200 = volume.rolling(200, min_periods=200).median()
    volume_ratio = volume / volume_median_200

    # Retorno de la barra y su desviación típica sobre las últimas 100 barras
    ret = close.pct_change()
    std_returns_100 = ret.rolling(100, min_periods=100).std()

    # Umbral de caída expresado en desviaciones típicas (valor negativo)
    drop_threshold = -d * std_returns_100

    # Posición del cierre dentro del rango de la propia barra (0 = mínimo, 1 = máximo)
    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.5)  # barra sin rango -> posición neutra

    # Marca de exclusión horaria (dos horas tras apertura de Londres)
    hour = pd.Series(df.index.hour, index=df.index)
    in_london_exclusion = hour.isin(_LONDON_EXCLUSION_HOURS)

    out = pd.DataFrame(index=df.index)
    out["volume_ratio"] = volume_ratio
    out["ret"] = ret
    out["std_returns_100"] = std_returns_100
    out["drop_threshold"] = drop_threshold
    out["close_position"] = close_position
    out["in_london_exclusion"] = in_london_exclusion.astype(bool)
    return out


def generate_signals(df, v, d, t, s):
    close = df["close"]
    ind = indicators(df, v, d, t, s)

    volume_ratio = ind["volume_ratio"]
    ret = ind["ret"]
    std_returns_100 = ind["std_returns_100"]
    drop_threshold = ind["drop_threshold"]
    close_position = ind["close_position"]
    in_london_exclusion = ind["in_london_exclusion"]

    valid = volume_ratio.notna() & ret.notna() & std_returns_100.notna()

    entry_candidate = (
        valid
        & (volume_ratio > v)
        & (ret <= drop_threshold)
        & (close_position <= (1.0 / 3.0))
        & (~in_london_exclusion)
    ).to_numpy()

    close_vals = close.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    prev_close_at_entry = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_recovery = close_vals[i] >= prev_close_at_entry
            hit_time = bars_held >= t
            hit_stop = close_vals[i] <= stop_price

            if hit_recovery or hit_time or hit_stop:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                prev_close_at_entry = np.nan
                stop_price = np.nan
            continue

        # No estamos en posición: evaluar entrada (requiere barra anterior disponible)
        if i == 0:
            continue
        if entry_candidate[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            prev_close_at_entry = close_vals[i - 1]
            std_at_entry = std_returns_100.iloc[i]
            stop_price = entry_price * (1.0 - s * std_at_entry)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s