import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (10, 50, "int"),
    "k_z": (0.3, 1.5, "float"),
    "k_v": (0.5, 2.5, "float"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, N, k_z, k_v, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Hora del broker: se asume que el índice es datetime y marca la hora de la barra (0,4,8,12,16,20 para 4h)
    hour = pd.Series(df.index.hour, index=df.index)

    # Ventana de referencia de precio: close[t-N..t-1], nunca incluye la barra actual
    price_median_prev = close.shift(1).rolling(N, min_periods=N).median()
    price_std_prev = close.shift(1).rolling(N, min_periods=N).std()
    price_min_prev = close.shift(1).rolling(N, min_periods=N).min()

    # Concesión normalizada por la dispersión de la propia ventana
    concession_z = (price_median_prev - close) / price_std_prev.replace(0.0, np.nan)

    # Mediana de volumen de las ultimas 20 barras con la MISMA hora del broker (causal: shift(1) dentro de cada grupo-hora)
    vol_hour_median_prev = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(20, min_periods=20).median()
    )

    volume_ratio = volume / vol_hour_median_prev.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "price_median_prev": price_median_prev,
            "price_std_prev": price_std_prev,
            "price_min_prev": price_min_prev,
            "concession_z": concession_z,
            "vol_hour_median_prev": vol_hour_median_prev,
            "volume_ratio": volume_ratio,
            "broker_hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k_z, k_v, hold_max):
    ind = indicators(df, N, k_z, k_v, hold_max)

    close = df["close"].values
    concession_z = ind["concession_z"].values
    volume_ratio = ind["volume_ratio"].values
    median_prev = ind["price_median_prev"].values
    min_prev = ind["price_min_prev"].values
    hour = ind["broker_hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    operable = hour != 0

    # Evento de precio fresco: condicion verdadera en t y FALSA en t-1
    price_event = np.zeros(n, dtype=bool)
    for i in range(n):
        if not np.isnan(concession_z[i]):
            price_event[i] = concession_z[i] > k_z

    price_event_fresh = np.zeros(n, dtype=bool)
    for i in range(1, n):
        price_event_fresh[i] = price_event[i] and (not price_event[i - 1])

    vol_cond = np.zeros(n, dtype=bool)
    for i in range(n):
        if not np.isnan(volume_ratio[i]):
            vol_cond[i] = volume_ratio[i] > k_v

    raw_signal = operable & price_event_fresh & vol_cond

    in_position = False
    bars_held = 0
    frozen_min = np.nan
    last_raw_idx = -10 - 1  # suficientemente atras para no bloquear al inicio

    for i in range(n):
        if raw_signal[i]:
            armed = (i - last_raw_idx) > 3
            last_raw_idx = i
        else:
            armed = False

        if in_position:
            bars_held += 1
            cond_a = bars_held >= hold_max
            cond_b = (not np.isnan(median_prev[i])) and (close[i] > median_prev[i])
            cond_c = (not np.isnan(frozen_min)) and (close[i] < frozen_min)

            if operable[i] and (cond_a or cond_b or cond_c):
                exits[i] = True
                in_position = False
                bars_held = 0
                frozen_min = np.nan
                # tras cerrar, en la misma barra no se puede volver a entrar
                continue

        if (not in_position) and armed:
            entries[i] = True
            in_position = True
            bars_held = 0
            frozen_min = min_prev[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits