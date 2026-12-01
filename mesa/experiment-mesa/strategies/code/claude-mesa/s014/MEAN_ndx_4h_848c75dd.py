import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (15, 90, "int"),
    "z_lo": (0.6, 2.0, "float"),
    "k": (0.5, 3.5, "float"),
}


def indicators(df, m, z_lo, k):
    close = df["close"]

    # Media de ventana cerrada: M[t] = media de close[t-1..t-m]
    M = close.shift(1).rolling(window=m, min_periods=m).mean()

    # x[t] = log(close[t]) - log(M[t])
    x = np.log(close) - np.log(M)

    # s[t] = desviacion tipica de x[t-1..t-250] (ventana constante, solo pasado)
    s = x.shift(1).rolling(window=250, min_periods=250).std()

    # z[t] = x[t] / s[t]
    z = x / s

    out = pd.DataFrame(index=df.index)
    out["M"] = M
    out["x"] = x
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df, m, z_lo, k):
    ind = indicators(df, m, z_lo, k)
    M = ind["M"]
    z = ind["z"]
    close = df["close"]

    n = len(df)
    hours = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    z_vals = z.values
    M_vals = M.values
    close_vals = close.values
    hour_vals = hours.values

    in_position = False
    bars_held = 0
    m_e = None
    pending_episode = False  # onset detectado pero no operable aun

    for t in range(n):
        zt = z_vals[t]
        zt_prev = z_vals[t - 1] if t > 0 else np.nan
        operable = hour_vals[t] != 0

        if in_position:
            bars_held += 1
            cond_revert = (not np.isnan(close_vals[t]) and not np.isnan(M_vals[t])
                           and close_vals[t] >= M_vals[t])
            cond_stop = (not np.isnan(zt)) and (zt <= -(z_lo + k))
            cond_time = bars_held >= min(m_e, 60)

            should_exit = cond_revert or cond_stop or cond_time

            if should_exit:
                if operable:
                    exits.iloc[t] = True
                    in_position = False
                    bars_held = 0
                    m_e = None
                else:
                    # posponer la salida a la siguiente barra operable
                    # marcamos para forzar salida en la proxima barra, sin re-evaluar condiciones
                    j = t + 1
                    while j < n and hour_vals[j] == 0:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                    in_position = False
                    bars_held = 0
                    m_e = None
            continue

        if pending_episode:
            # seguimos buscando primera barra operable mientras z siga por debajo del umbral
            if np.isnan(zt):
                pending_episode = False
                continue
            if zt <= -z_lo:
                if operable:
                    entries.iloc[t] = True
                    in_position = True
                    bars_held = 0
                    m_e = m
                    pending_episode = False
                # si no operable, seguimos esperando (pending_episode permanece True)
            else:
                # z ya volvio por encima del umbral: episodio descartado
                pending_episode = False
            continue

        # deteccion de inicio de episodio: primer cruce
        if (not np.isnan(zt)) and (not np.isnan(zt_prev)) and (zt <= -z_lo) and (zt_prev > -z_lo):
            if operable:
                entries.iloc[t] = True
                in_position = True
                bars_held = 0
                m_e = m
            else:
                pending_episode = True

    return entries, exits