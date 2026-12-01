import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_rango": (0.2, 2.0, "float"),
    "decil_min": (0.0, 0.4, "float"),
}


def _session_marks(df):
    """
    Identifica, usando solo el timestamp propio de cada barra (informacion de
    calendario/horario de sesion, conocida de antemano, no derivada de precios
    futuros), la primera y la ultima barra 2h de cada sesion de contado.
    No usa shift(-n) ni ninguna mirada hacia adelante sobre precios.
    """
    hours = pd.Series(df.index.hour, index=df.index)
    session_start_hour = hours.min()
    session_end_hour = hours.max()

    is_first_of_session = (hours == session_start_hour)
    is_last_of_session = (hours == session_end_hour)

    # id de sesion: cuenta acumulada (causal, solo pasado+presente) de inicios
    # de sesion -> agrupa las barras de cada dia sin usar informacion futura.
    session_id = is_first_of_session.cumsum()

    return is_first_of_session, is_last_of_session, session_id


def indicators(df, n_atr, umbral_rango, decil_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_first_of_session, is_last_of_session, session_id = _session_marks(df)

    # ATR causal: usa solo el cierre previo (shift(1), backward) y una media
    # movil trailing (sin center=True).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Rango de la sesion en curso: maximo y minimo expandido (cummax/cummin,
    # operaciones causales que solo usan barras ya cerradas hasta la actual)
    # dentro de cada sesion.
    session_high = high.groupby(session_id).cummax()
    session_low = low.groupby(session_id).cummin()
    session_range = session_high - session_low

    range_atr_ratio = session_range / atr.replace(0, np.nan)

    # Posicion del cierre dentro del rango de su propia barra (solo datos de
    # la barra actual, sin informacion futura).
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.5)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_range"] = session_range
    out["range_atr_ratio"] = range_atr_ratio
    out["close_position"] = close_position
    out["is_first_of_session"] = is_first_of_session.astype(int)
    out["is_last_of_session"] = is_last_of_session.astype(int)

    return out


def generate_signals(df, n_atr, umbral_rango, decil_min):
    ind = indicators(df, n_atr, umbral_rango, decil_min)

    is_last_of_session = ind["is_last_of_session"].astype(bool)
    is_first_of_session = ind["is_first_of_session"].astype(bool)

    calma_previa = ind["range_atr_ratio"] < umbral_rango
    cierre_no_extremo_bajo = ind["close_position"] >= decil_min

    entries = is_last_of_session & calma_previa & cierre_no_extremo_bajo
    entries = entries.fillna(False).astype(bool)

    exits = is_first_of_session.fillna(False).astype(bool)

    return entries, exits