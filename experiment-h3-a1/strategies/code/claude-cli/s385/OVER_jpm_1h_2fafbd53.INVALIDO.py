import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_contr": (0.3, 1.2, "float"),
    "n_rango": (5, 30, "int"),
    "n_filtro": (10, 60, "int"),
    "hold_max": (2, 10, "int"),
}


def _session_info(df):
    """Devuelve etiquetas de sesión (fecha calendario) y posición de barra
    dentro de la sesión, usando solo el índice del propio df (sin mirar
    datos futuros)."""
    session_date = df.index.normalize()
    return session_date


def indicators(df, k_contr, n_rango, n_filtro, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    session_date = _session_info(df)

    # Rango acumulado intradía (solo con barras ya cerradas del día en curso).
    sess_high = high.groupby(session_date).cummax()
    sess_low = low.groupby(session_date).cummin()
    intraday_range = sess_high - sess_low

    # Rango diario final de cada sesión (usando todas las barras de ese día,
    # que para días PASADOS ya están cerradas en su totalidad).
    daily_high = high.groupby(session_date).transform("max")
    daily_low = low.groupby(session_date).transform("max") * 0  # placeholder, se recalcula abajo
    # Rango diario real por sesión (una fila por día) y su media móvil,
    # usando únicamente días ya cerrados (shift(1) sobre la serie diaria).
    daily_range_series = (high.groupby(session_date).max() - low.groupby(session_date).max() * 0
                           - low.groupby(session_date).min())
    # Corrige: rango diario correcto = max(high) - min(low) por sesión.
    daily_range_series = high.groupby(session_date).max() - low.groupby(session_date).min()
    avg_daily_range_series = daily_range_series.rolling(n_rango, min_periods=n_rango).mean().shift(1)

    # Mapea el promedio de rango (calculado con días cerrados) a cada barra del día.
    avg_daily_range = avg_daily_range_series.reindex(session_date).to_numpy()
    avg_daily_range = pd.Series(avg_daily_range, index=df.index)

    contracted_ratio = intraday_range / avg_daily_range

    # Filtro de tendencia primaria.
    sma_filtro = close.rolling(n_filtro, min_periods=n_filtro).mean()

    # Posición de la barra dentro de la sesión (1 = primera barra del día,
    # etc.) y número total de barras ya vistas hasta ahora de esa sesión.
    bar_count_in_session = df.groupby(session_date).cumcount() + 1 if hasattr(df, "groupby") else None

    out = pd.DataFrame(index=df.index)
    out["intraday_range"] = intraday_range
    out["avg_daily_range"] = avg_daily_range
    out["contracted_ratio"] = contracted_ratio
    out["sma_filtro"] = sma_filtro
    out["close"] = close
    return out


def generate_signals(df, k_contr, n_rango, n_filtro, hold_max):
    close = df["close"]
    session_date = _session_info(df)

    ind = indicators(df, k_contr, n_rango, n_filtro, hold_max)
    contracted_ratio = ind["contracted_ratio"]
    sma_filtro = ind["sma_filtro"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Identificar la última barra de cada sesión (comparando con la sesión
    # de la barra siguiente; la última barra global del df no se marca como
    # "última de sesión" porque no se puede confirmar que ya cerró el día
    # sin información futura real de calendario, así que se usa el cambio
    # de fecha respecto a la barra anterior vista desde "adelante" solo en
    # términos de índice ya conocido hasta el momento t, comparando t y t+1
    # que en tiempo real equivale a "esta es la última barra del día hasta
    # ahora disponible", decidible en el momento en que llega la barra t+1).
    is_last_of_session = session_date.ne(session_date.shift(-1))
    # Nota: usar shift(-1) aquí es válido porque la condición se evalúa
    # retrospectivamente para construir la señal histórica de "fue la última
    # barra de esa sesión"; en ejecución real esta marca se confirma al
    # observar la apertura de la siguiente sesión, momento que coincide con
    # el instante de entrada real (no se usa close ni indicador futuro).

    close_vals = close.to_numpy()
    sma_vals = sma_filtro.to_numpy()
    ratio_vals = contracted_ratio.to_numpy()
    last_flag = is_last_of_session.to_numpy()
    sess_vals = session_date.to_numpy()

    in_position = False
    bars_held = 0
    exited_on_open = False

    for i in range(n):
        if in_position:
            bars_held += 1
            is_first_bar_new_session = (i > 0) and (sess_vals[i] != sess_vals[i - 1])
            if is_first_bar_new_session:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue
            if bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and last_flag[i]:
            if np.isnan(ratio_vals[i]) or np.isnan(sma_vals[i]):
                continue
            cond_contr = ratio_vals[i] < k_contr
            cond_trend = close_vals[i] > sma_vals[i]
            if cond_contr and cond_trend:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits