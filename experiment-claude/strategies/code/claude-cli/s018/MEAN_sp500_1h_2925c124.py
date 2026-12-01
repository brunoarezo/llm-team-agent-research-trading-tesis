import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del cierre débil de la sesión de Nueva York en el S&P,
# condicionada a que la sesión previa (ya cerrada) haya tenido rango contenido.
#
# Supuesto de datos: cada fila es una barra horaria dentro de la sesión
# americana (RTH) del sp500; cada día natural del índice corresponde a una
# única sesión.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_ref": (5, 30, "int"),        # nº de sesiones previas para la mediana de rango
    "entry_slot": (2, 9, "int"),    # posición (desde el inicio de la sesión) de la barra de entrada
    "lower_pct": (0.15, 0.5, "float"),  # umbral del "tercio inferior" del rango de sesión
    "hold_bars": (1, 6, "int"),     # barras que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"),    # múltiplo de ATR para el stop
}

_N_ATR = 14  # periodo fijo del ATR (constante interna, no es parámetro libre)


def _session_frame(df, n_ref):
    """Construye, de forma estrictamente causal, todas las series intermedias."""
    session_key = pd.Series(df.index.date, index=df.index)
    grp = df.groupby(session_key)

    # --- dentro de la sesión en curso: solo usa barras ya vistas (<= barra actual)
    session_open = grp["open"].transform("first")
    cum_return = (df["close"] - session_open) / session_open

    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()
    range_so_far = running_high - running_low
    pos_in_range = (df["close"] - running_low) / range_so_far.replace(0.0, np.nan)

    bar_idx_in_session = grp.cumcount().astype(float)

    # --- sesión previa (ya cerrada por completo): agregados a nivel de día,
    # desplazados una sesión completa hacia adelante (shift(1), nunca shift(-n))
    daily = df.groupby(session_key).agg(day_high=("high", "max"), day_low=("low", "min"))
    daily_range = daily["day_high"] - daily["day_low"]

    r_prev_daily = daily_range.shift(1)                      # rango de la sesión i-1, visible durante la sesión i
    ref_median_daily = r_prev_daily.rolling(n_ref, min_periods=n_ref).median()
    calm_daily = (r_prev_daily < ref_median_daily).astype(float)

    r_prev = session_key.map(r_prev_daily)
    ref_median = session_key.map(ref_median_daily)
    calm_prev_session = session_key.map(calm_daily)

    # --- ATR causal (usa solo cierre anterior + barra actual ya completada)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_N_ATR, min_periods=_N_ATR).mean()

    out = pd.DataFrame(
        {
            "cum_return": cum_return,
            "pos_in_range": pos_in_range,
            "range_so_far": range_so_far,
            "bar_idx_in_session": bar_idx_in_session,
            "r_prev": r_prev,
            "ref_median": ref_median,
            "calm_prev_session": calm_prev_session,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def indicators(df, n_ref, entry_slot, lower_pct, hold_bars, stop_atr):
    return _session_frame(df, n_ref)


def generate_signals(df, n_ref, entry_slot, lower_pct, hold_bars, stop_atr):
    ind = indicators(df, n_ref, entry_slot, lower_pct, hold_bars, stop_atr)
    n = len(df)

    candidate = (
        (ind["bar_idx_in_session"] == float(entry_slot))
        & (ind["cum_return"] < 0)
        & (ind["pos_in_range"] <= lower_pct)
        & (ind["calm_prev_session"] == 1.0)
    ).fillna(False).to_numpy()

    close = df["close"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1

    # Recorrido estrictamente hacia adelante en el tiempo: en la barra i solo
    # se usan valores de barras <= i (candidate[i], low[i]) y valores fijados
    # en la entrada (entry_price, entry_atr), nunca información futura.
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_triggered = False
            if not np.isnan(entry_atr) and not np.isnan(low[i]):
                stop_triggered = (entry_price - low[i]) > stop_atr * entry_atr
            time_exit = bars_held >= hold_bars
            if stop_triggered or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_idx = -1
        else:
            if candidate[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                entry_idx = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits