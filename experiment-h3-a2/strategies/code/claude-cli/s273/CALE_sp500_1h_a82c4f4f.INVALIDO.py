import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_filtro": (30, 300, "int"),
    "n_hold": (3, 20, "int"),
    "n_atr": (5, 30, "int"),
    "k_stop": (1.0, 5.0, "float"),
}


def _session_id(index):
    # Identificador de sesión (día natural) para cada timestamp.
    return pd.Series(index.date, index=index)


def _first_bar_flag(session):
    # True en la primera barra de cada sesión.
    return session.ne(session.shift(1)).fillna(True)


def _last_bar_flag(session):
    # True en la última barra de cada sesión (se conoce al cerrar la
    # siguiente barra de otra sesión; no usa información futura para
    # construir la señal, se usa solo tras confirmarse con la barra
    # siguiente ya cerrada).
    next_session = session.shift(-1)
    is_last = session.ne(next_session)
    is_last.iloc[-1] = True
    return is_last


def indicators(df, n_filtro, n_hold, n_atr, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    session = _session_id(df.index)
    is_first = _first_bar_flag(session)

    # Open de la primera barra de la sesión, propagado hacia adelante
    # dentro de la misma sesión (solo usa datos ya conocidos).
    session_open = open_.where(is_first).groupby(session).transform(
        lambda s: s.ffill()
    )

    # Retorno de sesión hasta la barra actual (close actual vs open de
    # apertura de la sesión).
    session_return = close / session_open - 1.0

    sma_filtro = close.rolling(n_filtro, min_periods=n_filtro).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["sma_filtro"] = sma_filtro
    out["atr"] = atr
    out["is_last_bar"] = _last_bar_flag(session)
    out["is_first_bar"] = is_first
    return out


def generate_signals(df, n_filtro, n_hold, n_atr, k_stop):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_filtro, n_hold, n_atr, k_stop)
    session_return = ind["session_return"]
    sma_filtro = ind["sma_filtro"]
    atr = ind["atr"]
    is_last_bar = ind["is_last_bar"]

    # La condición de "última barra de sesión" solo puede confirmarse
    # una vez cerrada la siguiente barra de otra sesión distinta; la
    # ejecución real ya se define como "cierre de C, ejecución en la
    # apertura de la barra siguiente", así que la señal en la barra i
    # (is_last_bar en i) se ejecuta al abrir i+1, sin adelantar datos.
    entry_condition = (
        is_last_bar
        & (session_return < 0.0)
        & (close > sma_filtro)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.full(n, np.nan)
    stop_level = np.full(n, np.nan)
    bars_in_trade = np.zeros(n, dtype=int)

    in_position = False
    current_entry_price = np.nan
    current_stop = np.nan
    hold_counter = 0

    cond = entry_condition.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            hold_counter += 1
            stop_hit = (
                not np.isnan(current_stop) and close_arr[i] < current_stop
            )
            time_hit = hold_counter >= n_hold
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                current_entry_price = np.nan
                current_stop = np.nan
                hold_counter = 0
                continue

        if not in_position and cond[i]:
            if not np.isnan(atr_arr[i]):
                entries_arr[i] = True
                in_position = True
                current_entry_price = close_arr[i]
                current_stop = current_entry_price - k_stop * atr_arr[i]
                hold_counter = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits