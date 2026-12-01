import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Nasdaq 2h: cadena de minimos ascendentes bajo techo anclado, espera corta
# ---------------------------------------------------------------------------
# Tipo: breakout largo.
#
# Entrada: tras una cadena de n_hl minimos consecutivos estrictamente
# ascendentes (terminando en la barra t), con techo R = high de la barra
# inmediatamente anterior a la cadena intacto durante toda la cadena, se
# espera hasta w_wait barras a que aparezca una barra u con close[u] > R.
# Se entra en la apertura de la barra siguiente a u, solo si esa barra cae
# en horario de broker 16-22 y con el mercado de EE.UU. (aproximado como
# dia habil) abierto; si no, la senal se descarta (nunca se difiere).
#
# Salida: en la apertura de la barra siguiente a la primera barra cuyo
# cierre caiga por debajo del minimo de la cadena que origino la senal, o
# al cumplirse hold_max barras desde la entrada, lo que ocurra antes. Si la
# salida cayera en la barra de hora 0, se ejecuta en la apertura de la
# barra de las 02:00 (la barra siguiente).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_hl": (2, 5, "int"),
    "w_wait": (1, 8, "int"),
    "hold_max": (6, 20, "int"),
}


def indicators(df, n_hl, w_wait, hold_max):
    n_hl = int(n_hl)
    w_wait = int(w_wait)
    hold_max = int(hold_max)

    low = df["low"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    chain_end = np.zeros(n, dtype=bool)
    ceiling_level = np.full(n, np.nan)
    chain_min_low = np.full(n, np.nan)

    for t in range(n_hl, n):
        ok = True
        for i in range(n_hl):
            # low[t-i] > low[t-i-1] para todo i de 0 a n_hl-1
            if not (low[t - i] > low[t - i - 1]):
                ok = False
                break
        if not ok:
            continue
        c = t - n_hl
        R = high[c]
        start = t - n_hl + 1
        ceiling_ok = True
        for b in range(start, t + 1):
            if high[b] > R:
                ceiling_ok = False
                break
        if ceiling_ok:
            chain_end[t] = True
            ceiling_level[t] = R
            chain_min_low[t] = np.min(low[start:t + 1])

    close_minus_R = close - ceiling_level  # magnitud continua de la ruptura potencial

    hour = df.index.hour.to_numpy()
    dayofweek = df.index.dayofweek.to_numpy()
    us_market_open = (dayofweek < 5).astype(float)  # aproximacion: dia habil

    out = pd.DataFrame(
        {
            "chain_end": chain_end,
            "ceiling_level": ceiling_level,
            "chain_min_low": chain_min_low,
            "close_minus_R": close_minus_R,
            "hour": hour.astype(float),
            "us_market_open": us_market_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_hl, w_wait, hold_max):
    n_hl = int(n_hl)
    w_wait = int(w_wait)
    hold_max = int(hold_max)

    ind = indicators(df, n_hl, w_wait, hold_max)

    chain_end = ind["chain_end"].to_numpy()
    R_arr = ind["ceiling_level"].to_numpy()
    chain_min_low = ind["chain_min_low"].to_numpy()
    hour = ind["hour"].to_numpy()
    us_open = ind["us_market_open"].to_numpy() > 0.5

    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    threshold = np.nan

    pending_R = np.nan
    pending_min_low = np.nan
    pending_deadline = -1
    pending_active = False

    for t in range(n):
        # --- gestion de salida si hay posicion abierta ---
        if in_position and t > entry_idx:
            breach = close[t - 1] < threshold
            forced = (t - entry_idx) >= hold_max
            if breach or forced:
                exit_bar = t
                if hour[exit_bar] == 0:
                    exit_bar = t + 1
                if exit_bar < n:
                    exits[exit_bar] = True
                in_position = False
                entry_idx = -1
                threshold = np.nan

        # --- gestion de senal pendiente / entrada ---
        if not in_position:
            if pending_active:
                if t <= pending_deadline:
                    if close[t] > pending_R:
                        # u = t, entrada en apertura de t+1
                        entry_bar = t + 1
                        if entry_bar < n:
                            h = hour[entry_bar]
                            if 16 <= h <= 22 and us_open[entry_bar]:
                                entries[entry_bar] = True
                                in_position = True
                                entry_idx = entry_bar
                                threshold = pending_min_low
                        pending_active = False
                        pending_R = np.nan
                        pending_min_low = np.nan
                        pending_deadline = -1
                else:
                    # caduco sin disparar
                    pending_active = False
                    pending_R = np.nan
                    pending_min_low = np.nan
                    pending_deadline = -1

            if not pending_active and not in_position and chain_end[t]:
                pending_active = True
                pending_R = R_arr[t]
                pending_min_low = chain_min_low[t]
                pending_deadline = t + w_wait

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits