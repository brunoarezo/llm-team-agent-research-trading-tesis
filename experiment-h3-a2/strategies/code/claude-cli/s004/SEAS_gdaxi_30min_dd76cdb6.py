import numpy as np
import pandas as pd

PARAM_SPACE = {
    "session_open_hour": (7.0, 11.0, "float"),   # hora aprox. de apertura de la sesión de contado alemana (CET)
    "session_close_hour": (15.0, 19.0, "float"),  # hora aprox. de cierre de la sesión de contado alemana (CET)
    "gap_filter_pct": (1.0, 4.0, "float"),        # multiplicador de la desv. típica para filtrar desplomes diurnos
    "vol_window": (10, 60, "int"),                # nº de sesiones diurnas usadas para estimar la volatilidad
}


def _session_masks(df, session_open_hour, session_close_hour):
    # Franja horaria de cada barra, en horas decimales (asume el índice ya está en la zona horaria de la sesión).
    time_frac = df.index.hour + df.index.minute / 60.0

    # Slot de 30' más próximo (por arriba) a la apertura declarada, y más próximo (por abajo) al cierre declarado.
    open_slot = np.ceil(session_open_hour * 2.0) / 2.0
    close_slot = np.floor(session_close_hour * 2.0) / 2.0

    open_mask = np.isclose(time_frac, open_slot, atol=1e-6)
    close_mask = np.isclose(time_frac, close_slot, atol=1e-6)
    return open_mask, close_mask


def indicators(df, session_open_hour, session_close_hour, gap_filter_pct, vol_window):
    open_mask, close_mask = _session_masks(df, session_open_hour, session_close_hour)
    dates = df.index.normalize()

    # Precio de apertura de la sesión de contado, propagado hacia adelante SOLO dentro del mismo día (causal).
    session_open_price = pd.Series(np.where(open_mask, df["open"], np.nan), index=df.index)
    session_open_price = session_open_price.groupby(dates).ffill()

    # Retorno acumulado de la sesión diurna en cada barra (solo tiene sentido pleno en la barra de cierre).
    day_return = (df["close"] - session_open_price) / session_open_price

    # Retorno de la sesión diurna, uno por día, tomado exactamente en la barra de cierre de sesión.
    close_bar_return = day_return.where(close_mask)
    per_date_close_return = close_bar_return.groupby(dates).mean()  # colapsa a un valor por fecha

    # Desv. típica de los retornos diurnos de las `vol_window` sesiones ANTERIORES (shift(1) => sin lookahead).
    min_periods = max(5, vol_window // 3)
    vol_std_per_date = (
        per_date_close_return.shift(1).rolling(vol_window, min_periods=min_periods).std()
    )

    # Se traslada el valor diario (ya causal) a todas las barras de ese mismo día.
    vol_std_full = vol_std_per_date.reindex(dates)
    vol_std_full.index = df.index

    threshold = -gap_filter_pct * vol_std_full

    out = pd.DataFrame(index=df.index)
    out["session_open_price"] = session_open_price
    out["day_return"] = day_return
    out["vol_std"] = vol_std_full
    out["threshold"] = threshold
    out["open_bar"] = open_mask.astype(int)
    out["close_bar"] = close_mask.astype(int)
    return out


def generate_signals(df, session_open_hour, session_close_hour, gap_filter_pct, vol_window):
    ind = indicators(df, session_open_hour, session_close_hour, gap_filter_pct, vol_window)

    close_bar = ind["close_bar"] == 1
    open_bar = ind["open_bar"] == 1

    # Sin histórico suficiente para estimar el umbral, no se filtra (se permite la entrada por defecto).
    thr = ind["threshold"].fillna(-np.inf)
    not_crash = ind["day_return"] > thr

    entries = (close_bar & not_crash).fillna(False).astype(bool)
    exits = open_bar.fillna(False).astype(bool)

    return entries, exits