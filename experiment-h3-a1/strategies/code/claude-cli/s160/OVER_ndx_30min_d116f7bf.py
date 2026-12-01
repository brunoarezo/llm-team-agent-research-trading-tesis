import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Horario de contado (NASDAQ / NDX), ANCLADO, no es parámetro de barrido.
# Se asume que el índice temporal marca el INICIO de cada barra de 30min.
#   - Barra de apertura de contado: 09:30 (cubre 09:30-10:00)
#   - Barra de cierre de contado:   15:30 (cubre 15:30-16:00, cierra a 16:00)
# ---------------------------------------------------------------------------
CASH_OPEN_HOUR, CASH_OPEN_MIN = 9, 30
CASH_CLOSE_HOUR, CASH_CLOSE_MIN = 15, 30

PARAM_SPACE = {
    "ret_umbral": (0.001, 0.02, "float"),   # magnitud mínima de retorno negativo de sesión
    "n_rango": (5, 60, "int"),              # nº de sesiones previas para la mediana de rango
    "range_mult": (0.3, 2.5, "float"),      # multiplicador exigido sobre esa mediana
    "hold_bars": (1, 6, "int"),             # barras de 30min tras la reapertura hasta salir
}


def _session_masks(df):
    hour = df.index.hour
    minute = df.index.minute
    is_open_bar = (hour == CASH_OPEN_HOUR) & (minute == CASH_OPEN_MIN)
    is_close_bar = (hour == CASH_CLOSE_HOUR) & (minute == CASH_CLOSE_MIN)
    cash_mask = (
        (hour > CASH_OPEN_HOUR) | ((hour == CASH_OPEN_HOUR) & (minute >= CASH_OPEN_MIN))
    ) & (
        (hour < CASH_CLOSE_HOUR) | ((hour == CASH_CLOSE_HOUR) & (minute <= CASH_CLOSE_MIN))
    )
    return (
        pd.Series(is_open_bar, index=df.index),
        pd.Series(is_close_bar, index=df.index),
        pd.Series(cash_mask, index=df.index),
    )


def _build_core(df, n_rango):
    """Construye, sin usar información posterior a cada barra, las series:
    session_return, session_range y range_median_prior (mediana del rango
    de las n_rango sesiones ANTERIORES a la actual, excluyéndola)."""
    is_open_bar, is_close_bar, cash_mask = _session_masks(df)
    date_idx = pd.Series(df.index.date, index=df.index)

    # Valor de cierre de la barra de apertura de contado, propagado SOLO
    # hacia adelante (ffill): en cualquier barra t, es el último valor de
    # apertura visto hasta t inclusive -> nunca usa datos futuros.
    session_open_val = df["close"].where(is_open_bar).ffill()

    # Rango expandido de la sesión de contado en curso, usando solo barras
    # de contado desde la apertura hasta la barra actual (cummax/cummin
    # dentro de cada día natural): en la barra de cierre coincide con el
    # rango completo de la sesión, sin mirar barras futuras.
    high_in_session = df["high"].where(cash_mask)
    low_in_session = df["low"].where(cash_mask)
    sess_high_cummax = high_in_session.groupby(date_idx).cummax()
    sess_low_cummin = low_in_session.groupby(date_idx).cummin()
    session_range_running = sess_high_cummax - sess_low_cummin

    # Muestreo únicamente en la barra de cierre de contado.
    session_return = ((df["close"] / session_open_val) - 1.0).where(is_close_bar)
    session_range_at_close = session_range_running.where(is_close_bar)

    # Serie reducida a una fila por sesión (las de cierre), en orden
    # cronológico. shift(1) garantiza que la mediana de las n_rango sesiones
    # usadas para el umbral de HOY excluye la sesión de HOY: solo pasado.
    daily_range = session_range_at_close.dropna()
    rolling_median_prior = daily_range.rolling(n_rango, min_periods=n_rango).median().shift(1)

    range_median_prior_full = pd.Series(np.nan, index=df.index)
    range_median_prior_full.loc[rolling_median_prior.index] = rolling_median_prior.values

    return session_return, session_range_at_close, range_median_prior_full, is_open_bar, is_close_bar


def indicators(df, ret_umbral, n_rango, range_mult, hold_bars):
    session_return, session_range, range_median_prior, is_open_bar, is_close_bar = _build_core(df, n_rango)
    range_threshold = range_median_prior * range_mult

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["session_range"] = session_range
    out["range_median_prior"] = range_median_prior
    out["range_threshold"] = range_threshold
    return out


def generate_signals(df, ret_umbral, n_rango, range_mult, hold_bars):
    session_return, session_range, range_median_prior, is_open_bar, is_close_bar = _build_core(df, n_rango)
    range_threshold = range_median_prior * range_mult

    cond_ret = session_return < -ret_umbral
    cond_range = session_range > range_threshold

    entries = (is_close_bar & cond_ret.fillna(False) & cond_range.fillna(False)).fillna(False)

    n = len(df)
    open_positions = np.flatnonzero(is_open_bar.to_numpy())
    entry_positions = np.flatnonzero(entries.to_numpy())

    exits_arr = np.zeros(n, dtype=bool)
    for pos in entry_positions:
        # primera barra de reapertura de contado ESTRICTAMENTE posterior
        # a la entrada (esto es gestión de la posición ya abierta, no
        # información usada para generar la señal de entrada).
        j = np.searchsorted(open_positions, pos, side="right")
        if j < len(open_positions):
            reopen_pos = open_positions[j]
            exit_pos = reopen_pos + (hold_bars - 1)
            if exit_pos >= n:
                exit_pos = n - 1
            exits_arr[exit_pos] = True
        else:
            # no hay reapertura futura en los datos: cerrar en la última barra.
            exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries.astype(bool), exits.astype(bool)