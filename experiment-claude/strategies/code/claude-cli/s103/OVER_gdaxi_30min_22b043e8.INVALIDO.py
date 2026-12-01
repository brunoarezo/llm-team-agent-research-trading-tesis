import pandas as pd
import numpy as np

# ------------------------------------------------------------------
# PARAM_SPACE
# ------------------------------------------------------------------
PARAM_SPACE = {
    "atr_n": (3, 15, "int"),        # barras usadas para el ATR (rango verdadero medio)
    "n_sessions": (20, 120, "int"), # ventana de sesiones pasadas para la mediana de ATR/volumen
    "hold_bars": (1, 6, "int"),     # nº de barra de 30min (desde la reapertura) donde se cierra
    "stop_atr": (0.5, 4.0, "float"),# stop de seguridad en múltiplos de ATR
}


def _true_range(df):
    """True range causal: solo usa el cierre anterior y el high/low actuales."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _session_structs(df):
    """Estructuras de sesión reutilizadas por indicators() y generate_signals().
    Todo causal: is_open_bar mira hacia atrás (shift(1)); is_close_bar usa
    la hora fija de cierre de contado de Fráncfort (17:00-17:30), que no es
    un parámetro sino un hecho del calendario de la bolsa.
    """
    day = pd.Series(df.index.normalize(), index=df.index)
    is_open_bar = day.ne(day.shift(1))  # primera barra de cada sesión (mira al pasado)
    is_close_bar = (df.index.hour == 17) & (df.index.minute == 0)  # barra fija 17:00-17:30
    is_close_bar = pd.Series(is_close_bar, index=df.index)
    session_vol_cum = df.groupby(day)["volume"].cumsum()  # causal dentro de cada dia
    return day, is_open_bar, is_close_bar, session_vol_cum


# ------------------------------------------------------------------
# indicators
# ------------------------------------------------------------------
def indicators(df, atr_n, n_sessions, hold_bars, stop_atr):
    day, is_open_bar, is_close_bar, session_vol_cum = _session_structs(df)

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # tabla reducida a las barras de cierre (una fila por sesion)
    session_df = pd.DataFrame({"atr": atr, "vol": session_vol_cum})[is_close_bar]

    # mediana de las n_sessions sesiones PREVIAS (shift(1) excluye la sesion actual)
    atr_median_prior = (
        session_df["atr"].shift(1).rolling(n_sessions, min_periods=n_sessions).median()
    )
    vol_median_prior = (
        session_df["vol"].shift(1).rolling(n_sessions, min_periods=n_sessions).median()
    )

    # se llevan a la resolucion intradiaria solo con ffill (informacion ya conocida)
    atr_full = atr.reindex(df.index)
    vol_full = session_vol_cum.reindex(df.index)
    atr_session_ref = atr.where(is_close_bar).ffill()
    vol_session_ref = session_vol_cum.where(is_close_bar).ffill()
    atr_median_full = atr_median_prior.reindex(df.index).ffill()
    vol_median_full = vol_median_prior.reindex(df.index).ffill()

    # nivel de stop continuo (informativo, usa solo datos de la barra actual)
    stop_level = df["close"] - stop_atr * atr

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr_full,
            "is_close_bar": is_close_bar.astype(int),
            "is_open_bar": is_open_bar.astype(int),
            "session_vol_cum": vol_full,
            "session_atr_ref": atr_session_ref,
            "session_vol_ref": vol_session_ref,
            "atr_median_prior_sessions": atr_median_full,
            "vol_median_prior_sessions": vol_median_full,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    # hold_bars no altera valores continuos, solo el timing de la salida
    # (se materializa en generate_signals); se declara para cumplir el contrato.
    _ = hold_bars
    return out


# ------------------------------------------------------------------
# generate_signals
# ------------------------------------------------------------------
def generate_signals(df, atr_n, n_sessions, hold_bars, stop_atr):
    day, is_open_bar, is_close_bar, session_vol_cum = _session_structs(df)
    ind = indicators(df, atr_n, n_sessions, hold_bars, stop_atr)

    n = len(df)
    close_arr = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    is_open_arr = is_open_bar.to_numpy()

    # --- condicion de entrada: sesion recien cerrada con actividad contraida ---
    session_df = pd.DataFrame(
        {"atr": ind["atr"], "vol": ind["session_vol_cum"]}
    )[is_close_bar]

    atr_median_prior = (
        session_df["atr"].shift(1).rolling(n_sessions, min_periods=n_sessions).median()
    )
    vol_median_prior = (
        session_df["vol"].shift(1).rolling(n_sessions, min_periods=n_sessions).median()
    )

    condition = (session_df["atr"] < atr_median_prior) & (session_df["vol"] < vol_median_prior)
    condition = condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    entries.loc[condition.index[condition.values]] = True
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entries_arr)

    for pos in entry_positions:
        entry_price = close_arr[pos]
        atr_entry = atr_arr[pos]
        if not np.isfinite(atr_entry):
            atr_entry = 0.0
        stop_level = entry_price - stop_atr * atr_entry

        # localizar la reapertura de la sesion siguiente (mira hacia adelante
        # solo para ubicar el propio horizonte de salida del trade, no para
        # decidir si entrar: es la definicion misma del periodo de tenencia)
        j = pos + 1
        while j < n and not is_open_arr[j]:
            j += 1
        if j >= n:
            continue  # no hay sesion siguiente en los datos, no se puede cerrar
        reopen_pos = j
        scheduled_exit = min(reopen_pos + (hold_bars - 1), n - 1)

        exit_pos = None
        for k in range(pos + 1, scheduled_exit + 1):
            if close_arr[k] <= stop_level:
                exit_pos = k
                break
        if exit_pos is None:
            exit_pos = scheduled_exit

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits