import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w_days": (2, 10, "int"),
    "buffer_d": (0.01, 0.20, "float"),
    "target_d": (0.1, 1.5, "float"),
    "hold_max": (3, 20, "int"),
}


def _daily_levels(df, w_days):
    """
    Para cada barra devuelve:
      hi_W : maximo de los maximos de los w_days dias de broker (00:00-22:00)
             completos e inmediatamente anteriores al dia de la barra actual.
      rng_D: rango (max-min) del ultimo de esos dias (el dia D, el inmediato
             anterior al dia de la barra actual).
    Todo se calcula exclusivamente con dias YA CERRADOS (nunca con el dia en curso).
    """
    day = df.index.normalize()

    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_high = daily_high.sort_index()
    daily_low = daily_low.sort_index()

    # hi_W para el dia d = max de daily_high en los w_days dias [d-w_days, d-1]
    # (rolling terminado en d-1, trasladado a la fila d con shift(1))
    hiW_by_day = daily_high.rolling(window=w_days, min_periods=w_days).max().shift(1)

    # rng_D para el dia d = rango del dia D = d-1 (el ultimo de la ventana)
    daily_rng = daily_high - daily_low
    rngD_by_day = daily_rng.shift(1)

    hi_W = hiW_by_day.reindex(day).to_numpy()
    rng_D = rngD_by_day.reindex(day).to_numpy()

    return pd.Series(hi_W, index=df.index), pd.Series(rng_D, index=df.index)


def indicators(df, w_days, buffer_d, target_d, hold_max):
    hi_W, rng_D = _daily_levels(df, w_days)
    threshold = hi_W + buffer_d * rng_D

    out = pd.DataFrame(index=df.index)
    out["hi_W"] = hi_W
    out["rng_D"] = rng_D
    out["threshold"] = threshold
    out["dist_to_threshold"] = df["close"] - threshold
    return out


def generate_signals(df, w_days, buffer_d, target_d, hold_max):
    ind = indicators(df, w_days, buffer_d, target_d, hold_max)
    hi_W = ind["hi_W"].to_numpy()
    rng_D = ind["rng_D"].to_numpy()

    close = df["close"].to_numpy()
    hour = df.index.hour.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_hour = (hour == 16) | (hour == 18) | (hour == 20)

    in_position = False
    entry_price = np.nan
    entry_rng = np.nan
    bars_held = 0
    deferred_exit = False

    for i in range(n):
        if not in_position:
            if (
                valid_hour[i]
                and not np.isnan(hi_W[i])
                and not np.isnan(rng_D[i])
                and rng_D[i] > 0
                and close[i] >= hi_W[i] + buffer_d * rng_D[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_rng = rng_D[i]
                bars_held = 0
                deferred_exit = False
            continue

        # hay posicion abierta
        bars_held += 1

        if deferred_exit:
            # la salida detectada en la barra anterior cayo en las 00:00;
            # se ejecuta en esta barra (la siguiente, de 02:00)
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_rng = np.nan
            bars_held = 0
            deferred_exit = False
            continue

        target_hit = close[i] >= entry_price + target_d * entry_rng
        stop_hit = close[i] <= entry_price - 0.5 * entry_rng
        time_hit = bars_held >= hold_max

        if target_hit or stop_hit or time_hit:
            if hour[i] == 0:
                # no se opera en la barra de 00:00: se traslada a la de 02:00
                deferred_exit = True
            else:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_rng = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits