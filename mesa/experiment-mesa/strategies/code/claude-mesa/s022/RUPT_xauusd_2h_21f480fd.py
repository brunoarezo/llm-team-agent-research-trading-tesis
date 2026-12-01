import numpy as np
import pandas as pd
import math

# --- Constantes NO optimizables -------------------------------------------
# Horas de broker en que el libro de Londres o Nueva York esta abierto.
SESSION_HOURS = (10, 12, 14, 16, 18, 20)
# Colchon unico, compartido por entrada y salida. Declarado explicitamente
# como NO parametro: no aparece en PARAM_SPACE y nunca se optimiza.
C = 0.4
# Ventana fija del ATR, independiente de j y de m.
ATR_WINDOW = 60

PARAM_SPACE = {
    "j": (2, 6, "int"),
    "m": (6, 36, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _session_ceiling_and_atr(df, j):
    """Devuelve (techo_j, atr60) alineados con df.index, sin usar informacion
    de la jornada en curso ni de barras futuras."""
    hour = df.index.hour
    is_session = pd.Series(np.isin(hour, SESSION_HOURS), index=df.index)

    # Dia de broker de cada barra (frontera de calendario, exogena).
    day = pd.Series(df.index.floor("D"), index=df.index)

    # Maximo de high SOLO entre las barras de sesion (Londres/NY) de cada dia.
    session_high_per_bar = df["high"].where(is_session)
    daily_session_high = session_high_per_bar.groupby(day).max()

    # Techo de las ultimas j jornadas YA CERRADAS (shift(1) excluye el dia en
    # curso), congelado: es el mismo valor durante toda la jornada siguiente.
    techo_daily = daily_session_high.shift(1).rolling(j, min_periods=j).max()

    techo_j = day.map(techo_daily)

    # ATR de ventana fija, rezagado una barra (usa solo barras ya cerradas).
    tr = _true_range(df)
    atr60 = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean().shift(1)

    return techo_j, atr60


def indicators(df, j, m):
    techo_j, atr60 = _session_ceiling_and_atr(df, j)
    upper_level = techo_j + C * atr60

    out = pd.DataFrame(index=df.index)
    out["techo_j"] = techo_j
    out["atr60"] = atr60
    out["upper_level"] = upper_level
    out["dist_to_upper"] = df["close"] - upper_level
    return out


def generate_signals(df, j, m):
    ind = indicators(df, j, m)
    techo_j = ind["techo_j"]
    atr60 = ind["atr60"]
    upper_level = ind["upper_level"]

    close = df["close"]
    hour = df.index.hour
    is_session = pd.Series(np.isin(hour, SESSION_HOURS), index=df.index)

    valid = techo_j.notna() & atr60.notna()

    # Condicion (2) cruda: supera el techo de sesiones con ese libro abierto.
    cond2 = (close > upper_level) & is_session & valid

    # Dormancia: ninguna de las m barras ANTERIORES cumplio cond2 (sin
    # importar si hubo o no posicion abierta en ese tramo).
    prior_cond2_any = (
        cond2.shift(1)
        .rolling(window=m, min_periods=1)
        .max()
        .fillna(0)
        .astype(bool)
    )
    raw_signal = cond2 & (~prior_cond2_any)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    max_hold = max(10, min(24, 6 * j))

    raw_signal_vals = raw_signal.to_numpy()
    close_vals = close.to_numpy()
    atr_vals = atr60.to_numpy()
    techo_vals = techo_j.to_numpy()
    hour_vals = np.asarray(hour)

    in_position = False
    entry_bar = -1
    nivel_e = np.nan
    pending_exit = False  # condicion de salida ya disparada, esperando hora operable

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            exit_triggered = pending_exit

            if not exit_triggered:
                if not np.isnan(atr_vals[i]) and close_vals[i] < nivel_e - C * atr_vals[i]:
                    exit_triggered = True
                elif bars_held >= max_hold:
                    exit_triggered = True

            if exit_triggered:
                if hour_vals[i] == 0:
                    # Barra no operable: se posterga a la siguiente barra operable.
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    nivel_e = np.nan
                    # no se entra en la misma barra en que se sale
                    continue

        if not in_position:
            if raw_signal_vals[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
                nivel_e = techo_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s