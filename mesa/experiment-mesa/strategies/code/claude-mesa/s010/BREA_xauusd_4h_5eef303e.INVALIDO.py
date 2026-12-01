import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Oro 4h: barra que cotiza entera por encima del techo de cierres,
# con margen exigido en rangos medios (breakout con filtro de magnitud)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "L_clr": (5, 20, "int"),        # cubre el sugerido [7, 10, 13]
    "m_margen": (0.05, 0.6, "float"),  # cubre el sugerido [0.15, 0.3, 0.45]
    "hold_max": (15, 50, "int"),    # cubre el sugerido [26, 34, 42]
}


def indicators(df, L_clr, m_margen, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_range = high - low

    # Techo de cierres: maximo de los L_clr cierres que terminan en t-1,
    # alineado en t (nunca usa el cierre de la barra actual).
    closes_ceiling = close.rolling(L_clr).max().shift(1)

    # R30: media de (H-L) sobre las 30 barras cerradas anteriores a t.
    R30 = bar_range.rolling(30).mean().shift(1)

    # Suelo de referencia: minimo de los 14 cierres anteriores a t
    # (se usara, fijo, en la barra de entrada).
    floor14 = close.rolling(14).min().shift(1)

    threshold = closes_ceiling + m_margen * R30

    # Valor continuo: cuanto supera (o no) el minimo de la barra al umbral.
    margin_over_threshold = low - threshold

    out = pd.DataFrame(
        {
            "closes_ceiling": closes_ceiling,
            "R30": R30,
            "floor14": floor14,
            "threshold": threshold,
            "margin_over_threshold": margin_over_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, L_clr, m_margen, hold_max):
    ind = indicators(df, L_clr, m_margen, hold_max)

    low = df["low"].to_numpy()
    open_ = df["open"].to_numpy()
    close = df["close"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    floor14 = ind["floor14"].to_numpy()

    n = len(df)
    hours = np.array([ts.hour for ts in df.index])

    raw_condition = low > threshold
    not_nan = ~np.isnan(threshold)
    not_midnight = hours != 0
    # La barra de senal NUNCA puede ser la de 00:00.
    signal_cond = raw_condition & not_nan & not_midnight

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_signal = False
    pending_exit = False
    entry_idx = -1
    floor_fixed = np.nan

    for i in range(n):
        h = hours[i]

        # --- Ejecucion de señal de ENTRADA pendiente ---
        if pending_signal and not in_position:
            if h == 0:
                # 00:00 nunca es barra operable: la senal sigue viva, sin recalcular.
                pass
            else:
                floor_candidate = floor14[i]
                if np.isnan(floor_candidate):
                    pending_signal = False
                elif open_[i] < floor_candidate:
                    # La apertura de entrada ya satisface la condicion de salida: se cancela.
                    pending_signal = False
                else:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    floor_fixed = floor_candidate
                    pending_signal = False

        # --- Ejecucion de SALIDA pendiente (quedo diferida por barra de 00:00) ---
        elif pending_exit and in_position:
            if h == 0:
                pass
            else:
                exits[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                floor_fixed = np.nan

        # --- Busqueda de nueva señal (solo sin posicion y sin señal pendiente) ---
        if (not in_position) and (not pending_signal) and (not pending_exit):
            if signal_cond[i]:
                pending_signal = True

        # --- Evaluacion de condiciones de SALIDA mientras hay posicion abierta ---
        if in_position and not pending_exit and entry_idx >= 0:
            bars_since_entry = i - entry_idx
            price_exit = (not np.isnan(floor_fixed)) and (close[i] < floor_fixed)
            hold_exit = bars_since_entry >= hold_max

            if price_exit or hold_exit:
                if h == 0:
                    # No se puede ejecutar en la barra de 00:00: se difiere.
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    floor_fixed = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s