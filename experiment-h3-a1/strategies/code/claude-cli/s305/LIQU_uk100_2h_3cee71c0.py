import pandas as pd
import numpy as np

# Horas (en el índice horario del dataframe) que representan las dos últimas
# barras de 2h de la sesión de Londres antes del cierre europeo. Es un hecho
# estructural del calendario de sesión, no un parámetro libre: por eso va
# fijo en el código y no en PARAM_SPACE.
CLOSING_HOURS = {14, 16}

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "pct_bajo": (0.05, 0.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, k, vol_n, pct_bajo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n, min_periods=vol_n).std()

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng  # 0 = cierre en el mínimo, 1 = en el máximo

    # Identificador de sesión (día calendario) construido de forma causal:
    # solo compara la fecha de la barra actual con la de la barra anterior,
    # nunca mira hacia adelante para saber cuántas barras quedan en la sesión.
    dates = pd.Series(df.index.normalize(), index=df.index)
    session_id = (dates != dates.shift(1)).cumsum()

    # Retorno acumulado de la sesión SOLO hasta la barra actual (causal).
    session_cumret = ret.groupby(session_id).cumsum()

    # Ventana de cierre de Londres determinada únicamente por la hora propia
    # de cada barra (dato conocido al cerrar esa barra), sin usar el tamaño
    # ni el final de la sesión.
    hour = pd.Series(df.index.hour, index=df.index)
    in_closing_window = hour.isin(CLOSING_HOURS)

    # Barra débil "cruda": caída anómala, cierre pegado al mínimo de su
    # propio rango, y sesión negativa hasta ese punto. Todo calculado con
    # datos de la propia barra o anteriores.
    weak_raw = (
        in_closing_window
        & (ret < -k * vol)
        & (close_pos <= pct_bajo)
        & (session_cumret < 0)
    )

    # Confirmación de agotamiento, evaluable en el cierre de la propia barra
    # débil (no usa nada posterior): no hace un mínimo nuevo por debajo del
    # mínimo de la barra anterior.
    no_new_low = low >= low.shift(1)
    weak_confirmed_close = weak_raw & no_new_low

    # Alternativa de confirmación cuando SÍ hizo mínimo nuevo: queda marcada
    # como "pendiente" y se resuelve con la apertura de la barra siguiente
    # (ver generate_signals), nunca con el shift(-1) de esta misma función.
    weak_pending_open = weak_raw & (~no_new_low)

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol": vol,
            "close_pos": close_pos,
            "session_cumret": session_cumret,
            "in_closing_window": in_closing_window.astype(float),
            "weak_raw": weak_raw.astype(float),
            "no_new_low": no_new_low.astype(float),
            "weak_confirmed_close": weak_confirmed_close.astype(float),
            "weak_pending_open": weak_pending_open.astype(float),
            "entry_high_ref": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, vol_n, pct_bajo, hold_max):
    ind = indicators(df, k, vol_n, pct_bajo, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    weak_confirmed_close = ind["weak_confirmed_close"].fillna(0).astype(bool)
    weak_pending_open = ind["weak_pending_open"].fillna(0).astype(bool)

    low_prev = df["low"].shift(1)
    open_ = df["open"]
    high = df["high"]
    close = df["close"]

    dates = pd.Series(df.index.normalize(), index=df.index)
    session_id = (dates != dates.shift(1)).cumsum().values

    # Señal de entrada evaluada en la barra t usando SOLO:
    # - la confirmación de la barra anterior (t-1), ya cerrada, o
    # - la apertura de la propia barra t comparada con el mínimo de t-1
    #   ("la barra siguiente abre sin continuar" la caída).
    confirmed_prev = weak_confirmed_close.shift(1).fillna(False)
    pending_prev = weak_pending_open.shift(1).fillna(False)
    open_no_continue = open_ >= low_prev

    entry_raw = confirmed_prev | (pending_prev & open_no_continue)
    entry_raw = entry_raw.fillna(False).to_numpy()

    highs = high.to_numpy()
    closes = close.to_numpy()

    in_position = False
    entry_high = np.nan
    entry_session = -1
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                in_position = True
                entry_high = highs[i]
                entry_session = session_id[i]
                bars_held = 0
                entries.iloc[i] = True
        else:
            bars_held += 1
            session_diff = session_id[i] - entry_session
            take_profit = closes[i] > entry_high
            time_stop = session_diff >= 2
            max_hold = bars_held >= hold_max
            if take_profit or time_stop or max_hold:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                entry_session = -1
                bars_held = 0

    return entries, exits