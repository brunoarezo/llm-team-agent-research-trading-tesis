import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2, 10, "int"),
    "theta": (0.3, 1.5, "float"),
    "vmult": (1.0, 3.0, "float"),
    "hold": (6, 18, "int"),
}

_SIGMA_WINDOW = 120   # 20 jornadas de broker de 6 barras/4h: ventana constante, no parametro
_MEDIAN_WINDOW = 20   # ultimas 20 apariciones de la misma hora de broker: ventana constante


def _hour_of_broker(df):
    return pd.Series(df.index.hour, index=df.index)


def _effective_hold(hold):
    # hold debe ser multiplo exacto de 6 barras (1 o 2 jornadas de broker)
    mult = int(round(hold / 6.0))
    if mult < 1:
        mult = 1
    return mult * 6


def indicators(df, k, theta, vmult, hold):
    close = df["close"]
    volume = df["volume"]

    log_close = np.log(close)

    # Retorno log acumulado de k barras (descuelgue)
    logret_k = log_close - log_close.shift(k)

    # Sigma de los retornos de 1 barra sobre 120 barras que terminan en t-1
    ret1 = log_close.diff()
    sigma = ret1.rolling(window=_SIGMA_WINDOW, min_periods=_SIGMA_WINDOW).std()
    sigma_lagged = sigma.shift(1)

    # Umbral escalado del descuelgue (negativo, solo lado corto del precio)
    threshold = -theta * sigma_lagged * np.sqrt(k)

    # Hora de broker y mediana de volumen de la misma hora, ultimas 20 apariciones,
    # excluyendo barras de hora 00:00 y la propia barra t (shift(1) dentro del grupo)
    hour = _hour_of_broker(df)
    hour_for_grouping = hour.where(hour != 0, other=-1)  # aisla 00:00 en su propio grupo
    vol_median_hour = volume.groupby(hour_for_grouping).transform(
        lambda x: x.shift(1).rolling(window=_MEDIAN_WINDOW, min_periods=_MEDIAN_WINDOW).median()
    )

    vol_ratio = volume / vol_median_hour

    out = pd.DataFrame(index=df.index)
    out["log_ret_k"] = logret_k
    out["sigma_1bar_120"] = sigma_lagged
    out["descuelgue_threshold"] = threshold
    out["hour_of_broker"] = hour
    out["vol_median_same_hour_20"] = vol_median_hour
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, k, theta, vmult, hold):
    ind = indicators(df, k, theta, vmult, hold)

    logret_k = ind["log_ret_k"]
    threshold = ind["descuelgue_threshold"]
    hour = ind["hour_of_broker"]
    vol_median = ind["vol_median_same_hour_20"]
    volume = df["volume"]

    valid = logret_k.notna() & threshold.notna() & vol_median.notna()
    not_midnight = hour != 0

    cond_descuelgue = logret_k <= threshold
    cond_actividad = volume >= (vmult * vol_median)

    raw_entry = valid & not_midnight & cond_descuelgue & cond_actividad
    raw_entry_arr = raw_entry.to_numpy()
    hour_arr = hour.to_numpy()

    hold_eff = _effective_hold(hold)
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_idx = -1

    for t in range(n):
        if in_position:
            if t == exit_idx:
                exits[t] = True
                in_position = False
            continue

        if raw_entry_arr[t]:
            entries[t] = True
            in_position = True
            target = t + hold_eff
            # Si la barra de salida teorica cae en hora 00:00, se empuja a la
            # siguiente barra operable (festivos, huecos de datos, cambios de horario)
            while target < n and hour_arr[target] == 0:
                target += 1
            exit_idx = target

    entries_series = pd.Series(entries, index=df.index)
    exits_series = pd.Series(exits, index=df.index)
    return entries_series, exits_series