import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_mom": (15, 80, "int"),
    "k_sigma": (0.3, 2.0, "float"),
    "vol_q": (0.3, 0.85, "float"),
    "w_exit": (3, 20, "int"),
}

# Constantes del diseño (no son parámetros libres: declarar w_vol/w_vol_hist/
# presupuesto de ciclo como PARAM_SPACE habría sido redundante, ya que la
# memoria mostró que w_vol es un eje inerte por encima de 0.95 de correlación
# con 100/250 barras).
W_VOL = 150          # ventana de volatilidad realizada (constante)
W_VOL_HIST = 750     # ventana para el cuantil propio de esa volatilidad
CYCLE_BUDGET = 30    # barras de 4h (~5 jornadas) de presupuesto de ciclo


def _is_midnight(index):
    return pd.Series(index.hour == 0, index=index)


def indicators(df, w_mom, k_sigma, vol_q, w_exit):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada de las ultimas W_VOL barras (constante)
    vol_now = log_ret.rolling(W_VOL).std()

    # Cuantil de esa propia volatilidad sobre su historia reciente (constante)
    vol_threshold = vol_now.rolling(W_VOL_HIST, min_periods=W_VOL_HIST).quantile(vol_q)

    # Momento: variacion relativa frente a w_mom barras atras, normalizada
    mom_ret = close / close.shift(w_mom) - 1.0
    mom_hurdle = k_sigma * vol_now * math.sqrt(1.0) * np.sqrt(w_mom)
    mom_excess = mom_ret - mom_hurdle

    # Nivel de salida tipo Donchian: minimo de los ultimos w_exit cierres
    # PREVIOS a la barra actual (no incluye la barra en curso).
    exit_level = close.shift(1).rolling(w_exit).min()
    dist_to_exit = close - exit_level

    vol_gap = vol_now - vol_threshold

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol_now": vol_now,
            "vol_threshold": vol_threshold,
            "vol_gap": vol_gap,
            "mom_ret": mom_ret,
            "mom_hurdle": mom_hurdle,
            "mom_excess": mom_excess,
            "exit_level": exit_level,
            "dist_to_exit": dist_to_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_mom, k_sigma, vol_q, w_exit):
    close = df["close"]
    ind = indicators(df, w_mom, k_sigma, vol_q, w_exit)

    cond_a = (close > close.shift(w_mom)) & (ind["mom_excess"] > 0)
    cond_b = ind["vol_gap"] > 0
    combined = (cond_a & cond_b).fillna(False)

    prev_combined = combined.shift(1).fillna(False)
    transition = combined & (~prev_combined)

    midnight = _is_midnight(df.index)

    # Entrada: solo en la transicion hacia el regimen ruidoso+momento, nunca
    # en la barra de las 00:00 del broker.
    entry_signal_raw = (transition & (~midnight)).fillna(False)

    exit_cond_raw = (close < ind["exit_level"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    pending_exit = False

    entry_arr = entry_signal_raw.to_numpy()
    exit_cond_arr = exit_cond_raw.to_numpy()
    midnight_arr = midnight.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
        else:
            bars_held = i - entry_idx
            stop_hit = exit_cond_arr[i]
            time_hit = bars_held >= CYCLE_BUDGET
            exit_due = pending_exit or stop_hit or time_hit

            if exit_due:
                if midnight_arr[i]:
                    # Nunca se opera en la barra de las 00:00: se difiere
                    # la liquidacion al cierre de la primera barra operable.
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits