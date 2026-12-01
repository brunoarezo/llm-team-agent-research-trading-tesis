import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_sesion": (4, 12, "int"),
    "ventana_mediana": (10, 60, "int"),
    "hold_bars": (6, 16, "int"),
    "hora_cierre": (20, 23, "int"),
}


def _session_range_series(df, n_barras_sesion, hora_cierre):
    """
    Para cada barra, calcula el rango verdadero de la 'sesion americana' que
    termina en esa barra: max(high) - min(low) de las ultimas n_barras_sesion
    barras. Solo se marca como valida (no NaN) en las barras cuya hora de
    cierre coincide con hora_cierre (proxy del cierre de contado NY).
    Todo usa datos ya cerrados (rolling hacia atras, sin center).
    """
    high = df["high"]
    low = df["low"]

    roll_high = high.rolling(window=n_barras_sesion, min_periods=n_barras_sesion).max()
    roll_low = low.rolling(window=n_barras_sesion, min_periods=n_barras_sesion).min()
    session_range = roll_high - roll_low

    hours = pd.Series(df.index.hour, index=df.index)
    is_close_bar = hours == hora_cierre

    session_range_at_close = session_range.where(is_close_bar)
    session_low_at_close = roll_low.where(is_close_bar)

    return session_range_at_close, session_low_at_close, is_close_bar


def indicators(df, n_barras_sesion, ventana_mediana, hold_bars, hora_cierre):
    session_range_at_close, session_low_at_close, is_close_bar = _session_range_series(
        df, n_barras_sesion, hora_cierre
    )

    # Solo con los valores materializados en las barras de cierre, calculamos
    # la mediana movil de las ultimas `ventana_mediana` observaciones diarias
    # equivalentes (una por dia, en la barra de cierre). Se hace ffill para
    # propagar el ultimo valor conocido a las barras intermedias sin usar
    # datos futuros.
    range_at_close_only = session_range_at_close.dropna()
    median_at_close_only = range_at_close_only.rolling(
        window=ventana_mediana, min_periods=ventana_mediana
    ).median()

    # Reconstruimos series alineadas con el indice completo, propagando hacia
    # adelante (ffill) el ultimo valor conocido -> nunca mira al futuro.
    session_range_full = session_range_at_close.reindex(df.index)
    median_range_full = median_at_close_only.reindex(df.index)
    session_low_full = session_low_at_close.reindex(df.index)

    session_range_full = session_range_full.ffill()
    median_range_full = median_range_full.ffill()
    session_low_full = session_low_full.ffill()

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range_full
    out["median_session_range"] = median_range_full
    out["session_low"] = session_low_full
    out["is_close_bar"] = is_close_bar.astype(float)
    out["calm_session"] = (session_range_full < median_range_full).astype(float)

    return out


def generate_signals(df, n_barras_sesion, ventana_mediana, hold_bars, hora_cierre):
    ind = indicators(df, n_barras_sesion, ventana_mediana, hold_bars, hora_cierre)

    hours = pd.Series(df.index.hour, index=df.index)
    is_close_bar = hours == hora_cierre

    # La condicion de calma debe evaluarse justo en la barra de cierre,
    # usando el rango de la sesion que acaba de terminar (ya materializado
    # en esa misma barra, sin mirar al futuro) frente a la mediana historica
    # (calculada solo con observaciones pasadas de barras de cierre).
    session_range_at_close, _, _ = _session_range_series(df, n_barras_sesion, hora_cierre)
    range_at_close_only = session_range_at_close.dropna()
    median_at_close_only = range_at_close_only.rolling(
        window=ventana_mediana, min_periods=ventana_mediana
    ).median()
    median_full_close_only = median_at_close_only.reindex(df.index)

    calm_at_close = (
        is_close_bar
        & session_range_at_close.notna()
        & median_full_close_only.notna()
        & (session_range_at_close < median_full_close_only)
    )

    entries = calm_at_close.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    session_low_full = ind["session_low"].to_numpy()
    low_vals = df["low"].to_numpy()

    for pos in entry_positions:
        stop_level = session_low_full[pos]
        exit_pos = min(pos + hold_bars, n - 1)

        # Salida forzada anticipada si el precio perfora el minimo de la
        # sesion americana previa (stop estructural fijado en la entrada).
        forced_exit_pos = None
        if not np.isnan(stop_level):
            for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
                if low_vals[j] < stop_level:
                    forced_exit_pos = j
                    break

        final_exit_pos = forced_exit_pos if forced_exit_pos is not None else exit_pos
        exits.iloc[final_exit_pos] = True

    return entries, exits