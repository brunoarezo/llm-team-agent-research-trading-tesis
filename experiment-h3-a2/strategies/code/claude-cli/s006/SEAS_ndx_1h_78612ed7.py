import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 400, "int"),
    "session_bars": (4, 10, "int"),
    "k_exit": (1, 5, "int"),
    "stop_pct": (0.01, 0.10, "float"),
}


def indicators(df, trend_len, session_bars, k_exit, stop_pct):
    # Filtro de régimen: SMA de largo plazo sobre el cierre (solo pasado, ventana causal).
    close = df["close"]
    sma_trend = close.rolling(window=int(trend_len), min_periods=int(trend_len)).mean()

    # Reconstrucción causal de la estructura de sesiones a partir del propio índice
    # (metadato de calendario conocido de antemano, no precio futuro).
    idx = pd.DatetimeIndex(df.index)
    date_vals = idx.normalize()
    n = len(df)

    is_open = np.zeros(n, dtype=bool)
    if n > 0:
        is_open[0] = True
    date_arr = date_vals.to_numpy()
    if n > 1:
        # Compara cada barra con la barra ANTERIOR (backward-looking, sin shift negativo):
        # marca la primera barra de cada día de sesión (la reapertura).
        is_open[1:] = date_arr[1:] != date_arr[:-1]

    # Posición dentro de la sesión: cuenta barras vistas hasta el momento dentro del
    # mismo día (cumcount es acumulativo hacia atrás, no usa barras futuras).
    day_pos = df.groupby(date_vals).cumcount()

    is_close_bar = (day_pos.to_numpy() == (int(session_bars) - 1))

    dist_to_sma = close - sma_trend
    rel_dist_to_sma = close / sma_trend - 1.0

    # k_exit y stop_pct no son indicadores de precio continuos: gobiernan el
    # temporizador de salida y el nivel de stop dentro de generate_signals.
    _ = (k_exit, stop_pct)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "dist_to_sma": dist_to_sma,
            "rel_dist_to_sma": rel_dist_to_sma,
            "day_pos": day_pos.astype(float),
            "is_open_bar": is_open.astype(float),
            "is_close_bar": is_close_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, session_bars, k_exit, stop_pct):
    ind = indicators(df, trend_len, session_bars, k_exit, stop_pct)

    close = df["close"].to_numpy(dtype=float)
    sma = ind["sma_trend"].to_numpy(dtype=float)
    is_open = ind["is_open_bar"].to_numpy() > 0.5
    is_close_bar = ind["is_close_bar"].to_numpy() > 0.5

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    k_exit_i = int(k_exit)
    stop = float(stop_pct)

    state_long = False
    entry_price = 0.0
    reopened = False
    bars_since_reopen = 0

    # Recorrido secuencial hacia adelante: en cada barra t solo se usa
    # información de barras <= t (close[t], sma[t], is_open[t], is_close_bar[t]
    # ya son causales). No hay acceso a datos posteriores a la barra actual.
    for t in range(n):
        if state_long:
            c = close[t]
            # Salida anticipada por stop de gap nocturno.
            if c <= entry_price * (1.0 - stop):
                exits_arr[t] = True
                state_long = False
                reopened = False
                continue

            if not reopened:
                if is_open[t]:
                    reopened = True
                    bars_since_reopen = 0
            else:
                bars_since_reopen += 1

            # Salida obligatoria: k_exit barras (1 = la propia barra de
            # reapertura) tras la primera barra de la sesión siguiente.
            if reopened and bars_since_reopen == (k_exit_i - 1):
                exits_arr[t] = True
                state_long = False
                reopened = False
        else:
            # Entrada: última barra completa de la sesión de contado,
            # con filtro de régimen (cierre por encima de la SMA larga).
            if is_close_bar[t] and not np.isnan(sma[t]) and close[t] > sma[t]:
                entries_arr[t] = True
                state_long = True
                entry_price = close[t]
                reopened = False
                bars_since_reopen = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits