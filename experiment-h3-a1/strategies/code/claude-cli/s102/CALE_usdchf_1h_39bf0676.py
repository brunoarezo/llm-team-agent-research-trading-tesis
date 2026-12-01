import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "cierre_hora": (14, 21, "int"),
    "lookback_bars": (3, 12, "int"),
    "vol_cap": (1.0, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, cierre_hora, lookback_bars, vol_cap, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ret_lookback = df["close"].pct_change(lookback_bars)

    rng = (df["high"] - df["low"])
    rng_mean_lookback = rng.rolling(lookback_bars).mean()
    rng_median_200 = rng.rolling(200).median()

    is_friday_close_bar = (dow == 4) & (hour == cierre_hora)
    is_monday_open_session = (dow == 0)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["ret_lookback"] = ret_lookback
    out["rng_mean_lookback"] = rng_mean_lookback
    out["rng_median_200"] = rng_median_200
    out["vol_ratio"] = rng_mean_lookback / rng_median_200
    out["is_friday_close_bar"] = is_friday_close_bar
    out["is_monday_open_session"] = is_monday_open_session
    return out


def generate_signals(df, cierre_hora, lookback_bars, vol_cap, hold_bars):
    ind = indicators(df, cierre_hora, lookback_bars, vol_cap, hold_bars)

    entries_cond = (
        ind["is_friday_close_bar"]
        & (ind["ret_lookback"] < 0)
        & (ind["vol_ratio"] <= vol_cap)
        & ind["ret_lookback"].notna()
        & ind["vol_ratio"].notna()
    )

    entries = entries_cond.fillna(False)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    dow = ind["dow"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not entries_arr[i]:
            continue
        # Buscar la reapertura del lunes tras esta entrada de viernes.
        monday_open_idx = None
        for j in range(i + 1, n):
            if dow[j] == 0:
                monday_open_idx = j
                break
            if dow[j] not in (5, 6) and j > i:
                # Ya pasamos el fin de semana sin encontrar lunes (raro); seguir buscando
                pass
        if monday_open_idx is None:
            # No hay barra de lunes disponible en los datos (final de la muestra):
            # cerrar en la última barra disponible.
            exits_arr[n - 1] = True
            continue

        exit_idx = monday_open_idx + hold_bars
        # Limitar al cierre del lunes: buscar la última barra que sigue siendo lunes.
        last_monday_idx = monday_open_idx
        k = monday_open_idx
        while k < n and dow[k] == 0:
            last_monday_idx = k
            k += 1

        if exit_idx > last_monday_idx:
            exit_idx = last_monday_idx

        if exit_idx >= n:
            exit_idx = n - 1

        exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits