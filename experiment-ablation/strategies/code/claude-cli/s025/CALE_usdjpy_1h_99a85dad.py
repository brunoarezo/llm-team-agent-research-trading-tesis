import pandas as pd
import numpy as np

# --- Horas estructurales de las sesiones (UTC, fijas: no son parámetros porque
#     definen el fenómeno de mercado, no algo a optimizar) ---
NY_CLOSE_HOUR = 21      # última barra "normal" de Nueva York (cierra ~22:00 UTC)
TOKYO_ENTRY_HOUR = 23   # última barra 1h antes de la apertura de Tokio (00:00 UTC)
LONDON_OPEN_HOUR = 8    # barra que coincide con la apertura de Londres

PARAM_SPACE = {
    "lookback_days": (10, 50, "int"),   # ventana de días para la desv. típica del tramo, centrada en 30
    "entry_z": (0.1, 1.3, "float"),     # múltiplo de desv. típica para disparar entrada, centrado en 0.7
    "stop_z": (0.3, 2.7, "float"),      # múltiplo de desv. típica para el stop, centrado en 1.5
}


def indicators(df, lookback_days, entry_z, stop_z):
    hour = df.index.hour
    is_entry_bar = hour == TOKYO_ENTRY_HOUR

    # Retorno acumulado desde el cierre de Nueva York (2 barras atrás: 21h -> 23h),
    # solo tiene sentido evaluarlo en la barra previa a la apertura de Tokio.
    raw_ret = df["close"] / df["close"].shift(2) - 1
    session_return = raw_ret.where(is_entry_bar)

    # Desviación típica histórica del retorno del tramo, calculada SOLO con
    # observaciones pasadas del mismo tramo horario (shift(1) evita usar el
    # propio día en su propia referencia -> nada de lookahead).
    entry_vals = session_return.dropna()
    min_periods = max(5, lookback_days // 3)
    std_at_entry = (
        entry_vals.rolling(window=lookback_days, min_periods=min_periods).std().shift(1)
    )

    session_std = pd.Series(np.nan, index=df.index)
    session_std.loc[std_at_entry.index] = std_at_entry.values

    entry_threshold = entry_z * session_std
    stop_threshold = stop_z * session_std

    return pd.DataFrame(
        {
            "session_return": session_return,
            "session_std": session_std,
            "entry_threshold": entry_threshold,
            "stop_threshold": stop_threshold,
        },
        index=df.index,
    )


def generate_signals(df, lookback_days, entry_z, stop_z):
    ind = indicators(df, lookback_days, entry_z, stop_z)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour.to_numpy()
    close = df["close"].to_numpy()
    sess_ret = ind["session_return"].to_numpy()
    entry_thr = ind["entry_threshold"].to_numpy()
    stop_thr = ind["stop_threshold"].to_numpy()

    n = len(df)
    in_position = False
    entry_price = np.nan
    active_stop_thr = np.inf

    i = 0
    while i < n:
        if not in_position:
            if (
                hours[i] == TOKYO_ENTRY_HOUR
                and not np.isnan(sess_ret[i])
                and not np.isnan(entry_thr[i])
                and sess_ret[i] < 0.0
                and abs(sess_ret[i]) > entry_thr[i]
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                active_stop_thr = stop_thr[i] if not np.isnan(stop_thr[i]) else np.inf
            i += 1
        else:
            current_ret = close[i] / entry_price - 1.0
            if current_ret <= -active_stop_thr:
                exits.iloc[i] = True
                in_position = False
            elif hours[i] == LONDON_OPEN_HOUR:
                exits.iloc[i] = True
                in_position = False
            i += 1

    return entries, exits