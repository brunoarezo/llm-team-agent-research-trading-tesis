import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ch": (4, 20, "int"),
    "k_recent": (3, 12, "int"),
    "giveback_frac": (0.15, 0.85, "float"),
    "hold_max": (8, 60, "int"),
}


def indicators(df, n_ch, k_recent, giveback_frac, hold_max):
    close = df["close"]
    low = df["low"]

    prev_min_close = close.shift(1).rolling(window=n_ch, min_periods=n_ch).min()
    prev_max_close = close.shift(1).rolling(window=n_ch, min_periods=n_ch).max()

    shakeout = close < prev_min_close
    reconquest_raw = close > prev_max_close

    prev_prev_max_close = prev_max_close.shift(1)
    reconquest_first_time = reconquest_raw & ~(close.shift(1) > prev_prev_max_close)

    # existe una sacudida en j con t-k_recent <= j < t
    shakeout_recent = (
        shakeout.shift(1)
        .rolling(window=k_recent, min_periods=1)
        .max()
        .fillna(0)
        .astype(bool)
    )

    hour = df.index.hour
    is_midnight = pd.Series(hour == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["prev_min_close"] = prev_min_close
    out["prev_max_close"] = prev_max_close
    out["shakeout"] = shakeout
    out["reconquest_raw"] = reconquest_raw
    out["reconquest_first_time"] = reconquest_first_time
    out["shakeout_recent"] = shakeout_recent
    out["is_midnight"] = is_midnight
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, n_ch, k_recent, giveback_frac, hold_max):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, n_ch, k_recent, giveback_frac, hold_max)
    shakeout = ind["shakeout"].to_numpy()
    reconquest_first_time = ind["reconquest_first_time"].to_numpy()
    shakeout_recent = ind["shakeout_recent"].to_numpy()
    is_midnight = ind["is_midnight"].to_numpy()
    close_v = close.to_numpy()
    low_v = low.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    E = np.nan
    S = np.nan
    P = np.nan

    # Para encontrar la sacudida mas reciente antes de t, mantenemos el ultimo indice de sacudida
    last_shakeout_idx = -1

    i = 0
    while i < n:
        if not in_position:
            if last_shakeout_idx != -1 and shakeout[i]:
                last_shakeout_idx = i
            elif shakeout[i]:
                last_shakeout_idx = i

            # condicion base de señal en barra i (evaluada sobre barra cerrada i)
            signal_ok = bool(shakeout_recent[i]) and bool(reconquest_first_time[i])

            exec_idx = None
            if signal_ok:
                if is_midnight[i]:
                    # desplazar a la barra 04:00 siguiente (asumimos la barra i+1)
                    j = i + 1
                    if j < n:
                        # debe seguir cumpliendo (2): close[j] > max(close[j-n_ch..j-1])
                        # recompute prev_max_close para j ya esta en ind
                        prev_max_close_j = ind["prev_max_close"].iloc[j]
                        if not math.isnan(prev_max_close_j) and close_v[j] > prev_max_close_j:
                            exec_idx = j
                else:
                    exec_idx = i

            if exec_idx is not None:
                # buscar la sacudida mas reciente j con j < exec_idx (o <= i segun definicion)
                # buscamos el ultimo True en shakeout hasta el indice i (barra de deteccion original)
                j_shake = -1
                lookback_start = max(0, i - k_recent)
                for jj in range(i - 1, lookback_start - 1, -1):
                    if jj >= 0 and shakeout[jj]:
                        j_shake = jj
                        break
                # tambien considerar que la propia barra i pudo ser sacudida (shakeout_recent mira shift(1))
                if j_shake == -1:
                    for jj in range(i, lookback_start - 1, -1):
                        if shakeout[jj]:
                            j_shake = jj
                            break

                if j_shake != -1:
                    E_candidate = close_v[exec_idx]
                    S_candidate = np.min(low_v[j_shake:exec_idx + 1])
                    if S_candidate < E_candidate:
                        entries[exec_idx] = True
                        in_position = True
                        entry_idx = exec_idx
                        E = E_candidate
                        S = S_candidate
                        P = E
                        i = exec_idx
        else:
            # gestion de la posicion abierta, evaluamos en barra i (barra cerrada)
            if i >= entry_idx:
                if close_v[i] > P:
                    P = close_v[i]

                invalidacion = close_v[i] <= S
                devolucion = (P > E) and (close_v[i] <= P - giveback_frac * (P - E))
                tiempo = (i - entry_idx) >= hold_max

                exit_triggered = invalidacion or devolucion or tiempo

                if exit_triggered:
                    exit_idx = i
                    if is_midnight[i]:
                        j = i + 1
                        if j < n:
                            exit_idx = j
                        else:
                            exit_idx = i
                    exits[exit_idx] = True
                    in_position = False
                    entry_idx = -1
                    E = np.nan
                    S = np.nan
                    P = np.nan
                    i = exit_idx
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s