import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (3, 10, "int"),
    "theta": (0.35, 0.75, "float"),
    "vmult": (1.1, 2.1, "float"),
    "hold": (8, 18, "int"),
}


def _broker_hour(index):
    return pd.Series(index, index=index).index.hour if False else index.hour


def indicators(df, k, theta, vmult, hold):
    close = df["close"]
    volume = df["volume"]
    hours = df.index.hour

    log_close = np.log(close)
    ret1 = log_close.diff()

    # desviacion tipica de retornos de 1 barra sobre 120 barras que terminan en t-1
    sigma = ret1.rolling(window=120, min_periods=120).std().shift(1)

    # retorno log acumulado de k barras hasta t: log(close(t)/close(t-k))
    ret_k = log_close - log_close.shift(k)

    # umbral de caida escalada
    scaled_drop = ret_k / (sigma * np.sqrt(k))
    scaled_drop = scaled_drop.where(sigma > 0)

    # mediana de volumen de las ultimas 20 barras con la misma hora de broker,
    # excluyendo barras de hora 00:00 y la propia barra t
    is_hour00 = hours == 0
    vol_same_hour_median = pd.Series(index=df.index, dtype=float)
    vol_values = volume.values
    hour_values = hours.values
    n = len(df)
    # precompute per-hour history lists incrementally
    hour_hist = {}
    out = np.full(n, np.nan)
    for i in range(n):
        h = hour_values[i]
        if h != 0:
            hist = hour_hist.get(h)
            if hist is not None and len(hist) >= 20:
                out[i] = np.median(hist[-20:])
        # update history AFTER computing (excludes current bar), but include
        # even hour-0 bars? No: hour-0 bars never share hour with non-zero hours
        # so they never enter any hour bucket except h=0, which we never query.
        hist = hour_hist.setdefault(h, [])
        hist.append(vol_values[i])
    vol_same_hour_median = pd.Series(out, index=df.index)

    activity_ratio = volume / vol_same_hour_median

    result = pd.DataFrame(
        {
            "sigma": sigma,
            "ret_k": ret_k,
            "scaled_drop": scaled_drop,
            "vol_same_hour_median": vol_same_hour_median,
            "activity_ratio": activity_ratio,
            "is_hour00": is_hour00.astype(float),
        },
        index=df.index,
    )
    return result


def generate_signals(df, k, theta, vmult, hold):
    ind = indicators(df, k, theta, vmult, hold)
    n = len(df)
    hours = df.index.hour
    is_entry_eligible = hours != 0

    scaled_drop = ind["scaled_drop"]
    activity_ratio = ind["activity_ratio"]

    cond_drop = scaled_drop <= -theta
    cond_activity = activity_ratio >= vmult

    raw_signal = (cond_drop & cond_activity & is_entry_eligible).fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    hours_arr = hours.to_numpy()

    i = 0
    while i < n:
        if not in_position:
            if raw_signal[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            target_idx = entry_idx + hold
            if i >= target_idx:
                # buscar la primera barra operable (hora distinta de 00:00)
                # en target_idx o posterior
                exit_idx = target_idx
                while exit_idx < n and hours_arr[exit_idx] == 0:
                    exit_idx += 1
                if exit_idx < n and i == exit_idx:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                elif exit_idx >= n:
                    # no hay barra operable disponible; no se puede cerrar aun
                    pass
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s