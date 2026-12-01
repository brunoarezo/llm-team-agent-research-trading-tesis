import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Parametros libres: j (profundidad en jornadas cerradas para el nivel N) y
# m (barras de dormancia exigidas antes de aceptar un nuevo asalto al techo).
# Ambos alteran directamente las entradas: j cambia el nivel N contra el que
# se compara el close y el tope de tenencia de la salida; m cambia el filtro
# de dormancia que habilita o bloquea cada ruptura.
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "j": (1, 5, "int"),
    "m": (5, 30, "int"),
}

# Constantes fijas de la idea (no son parametros, no se optimizan).
COLCHON = 0.4            # c, identico en entrada y salida
ATR_LEN = 14              # ventana fija del ATR, rezagada una barra
SESSION_HOURS = {16, 18, 20, 22}   # horas de broker con el contado de EE.UU. abierto
ENTRY_EXIT_HOURS = {16, 18, 20}    # horas evaluables para entrar y para salir


def _atr14(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Media de las 14 barras que terminan en la barra anterior -> rezago de 1.
    atr = tr.rolling(window=ATR_LEN, min_periods=ATR_LEN).mean().shift(1)
    return atr


def _nivel_N(df, j):
    """N congelado al abrir cada jornada: maximo de los high de las barras de
    sesion de las j jornadas de broker YA CERRADAS (sin la jornada en curso)."""
    idx = df.index
    day_key = pd.DatetimeIndex(idx.normalize())
    hours = idx.hour
    is_session = np.isin(hours, list(SESSION_HOURS))
    session_high = pd.Series(np.where(is_session, df["high"].values, np.nan), index=day_key)

    daily_max = session_high.groupby(level=0).max()
    daily_max = daily_max.sort_index()

    # Rolling de j jornadas cerradas, desplazado una jornada para no usar la
    # jornada en curso.
    N_daily = daily_max.rolling(window=j, min_periods=j).max().shift(1)

    N = N_daily.reindex(day_key)
    N.index = idx
    return N


def _raw_breakout(df, N, atr):
    upper = N + COLCHON * atr
    return (df["close"] > upper), upper


def indicators(df, j, m):
    atr = _atr14(df)
    N = _nivel_N(df, j)
    raw_breakout, upper = _raw_breakout(df, N, atr)

    # Cuantas rupturas crudas hubo en las m barras previas (sin contar la
    # barra actual) -> valor continuo que expone el mecanismo de dormancia.
    prior_breakouts = raw_breakout.astype(float).shift(1).rolling(window=m, min_periods=1).sum()

    out = pd.DataFrame(
        {
            "atr14": atr,
            "nivel_N": N,
            "umbral_superior": upper,
            "umbral_inferior": N - COLCHON * atr,
            "raw_breakout": raw_breakout.astype(float),
            "rupturas_previas_m": prior_breakouts,
        },
        index=df.index,
    )
    return out


def generate_signals(df, j, m):
    atr = _atr14(df)
    N = _nivel_N(df, j)
    raw_breakout, upper = _raw_breakout(df, N, atr)

    hours = df.index.hour
    entry_exit_mask = np.isin(hours, list(ENTRY_EXIT_HOURS))

    # Dormancia: ninguna de las m barras anteriores (incluidas las
    # transcurridas con posicion abierta) cumplio la ruptura cruda.
    prior_breakouts = raw_breakout.astype(float).shift(1).rolling(window=m, min_periods=1).sum()
    dormancy_ok = prior_breakouts.fillna(0) == 0

    entries_candidate = entry_exit_mask & raw_breakout.values & dormancy_ok.values & N.notna().values & atr.notna().values

    hold_limit = min(max(4 * j, 4), 8)

    close = df["close"].values
    atr_vals = atr.values
    n_vals = N.values
    n_bars = len(df)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1
    nivel_e = np.nan

    for i in range(n_bars):
        if not in_position:
            if entries_candidate[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                nivel_e = n_vals[i]
        else:
            if entry_exit_mask[i]:
                bars_held = i - entry_idx
                a = (not np.isnan(atr_vals[i])) and (close[i] < nivel_e - COLCHON * atr_vals[i])
                b = bars_held >= hold_limit
                if a or b:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    nivel_e = np.nan
            # Si la hora no es evaluable (incluida la barra de 00:00), no se
            # hace nada: la condicion de tope sigue vigente y se resuelve en
            # la siguiente barra con hora en {16,18,20} (guarda explicita).

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits