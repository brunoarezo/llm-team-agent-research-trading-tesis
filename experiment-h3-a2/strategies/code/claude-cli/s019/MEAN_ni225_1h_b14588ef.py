import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "close_pos_thresh": (0.15, 0.5, "float"),
    "hold_bars": (2, 24, "int"),
    "session_start_hour": (0, 23, "int"),
}

# Duración fija de la sesión de contado de Tokio (horas). No es un parámetro
# libre porque es un hecho del mercado (horario de negociación), no un ajuste
# de la estrategia.
_SESSION_LENGTH_HOURS = 6


def _off_session_mask(index, session_start_hour):
    hours = index.hour.values
    # Horas dentro de la sesión de Tokio: [session_start_hour, session_start_hour + longitud)
    in_session = ((hours - session_start_hour) % 24) < _SESSION_LENGTH_HOURS
    return ~in_session


def indicators(df, n_atr, k_atr, close_pos_thresh, hold_bars, session_start_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR calculado solo con barras estrictamente anteriores a la actual
    # (shift(1) antes del rolling) para no incluir la propia barra en su umbral.
    atr_prior = true_range.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    range_over_atr = true_range / atr_prior

    bar_span = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_span

    off_session = pd.Series(_off_session_mask(df.index, session_start_hour), index=df.index)

    dislocated = (
        (true_range > k_atr * atr_prior)
        & (close_position <= close_pos_thresh)
        & off_session
    ).fillna(False)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr_prior": atr_prior,
            "range_over_atr": range_over_atr,
            "close_position": close_position,
            "off_session": off_session.astype(float),
            "dislocated": dislocated.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_atr, close_pos_thresh, hold_bars, session_start_hour):
    ind = indicators(df, n_atr, k_atr, close_pos_thresh, hold_bars, session_start_hour)
    dislocated = ind["dislocated"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if n < 2:
        return entries, exits

    hours = df.index.hour.values
    high_vals = df["high"].values

    def is_session(h):
        return ((h - session_start_hour) % 24) < _SESSION_LENGTH_HOURS

    in_position = False
    bars_since_entry = 0
    dislocation_high = None

    # Recorremos barra a barra: al cerrar la barra t, decidimos la señal que
    # se ejecutará en la apertura de la barra t+1. Así nunca se usa
    # información posterior a la barra ya cerrada.
    for t in range(n - 1):
        nxt = t + 1

        if not in_position:
            if dislocated.iloc[t]:
                entries.iloc[nxt] = True
                in_position = True
                bars_since_entry = 0
                dislocation_high = high_vals[t]
        else:
            bars_since_entry += 1
            exit_now = False

            if high_vals[t] > dislocation_high:
                exit_now = True
            elif bars_since_entry >= hold_bars:
                exit_now = True
            else:
                cur_h = hours[t]
                nxt_h = hours[nxt]
                # Cierre forzoso: la barra actual está fuera de sesión y la
                # siguiente ya reabre Tokio -> no arrastramos la posición.
                if (not is_session(cur_h)) and is_session(nxt_h):
                    exit_now = True

            if exit_now:
                exits.iloc[nxt] = True
                in_position = False
                dislocation_high = None

    return entries, exits