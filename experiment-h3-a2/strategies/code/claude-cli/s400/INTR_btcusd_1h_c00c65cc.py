import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 12, "int"),
    "lookback_horas": (2, 8, "int"),
    "quantil_actividad": (0.2, 0.6, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, lookback_horas, quantil_actividad, hold_bars):
    close = df["close"]
    volume = df["volume"]

    hour = df.index.hour

    # Actividad de tics acumulada de las ultimas lookback_horas barras (cerradas)
    tick_activity = volume.rolling(lookback_horas, min_periods=lookback_horas).sum()

    # Umbral de actividad: cuantil sobre las ultimas 30 jornadas (30*24 barras horarias)
    window_30d = 30 * 24
    activity_threshold = tick_activity.rolling(
        window_30d, min_periods=window_30d
    ).quantile(quantil_actividad)

    # Retorno acumulado de las ultimas lookback_horas barras
    cum_return = close / close.shift(lookback_horas) - 1.0

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["tick_activity"] = tick_activity
    out["activity_threshold"] = activity_threshold
    out["cum_return"] = cum_return
    out["illiquid_flag"] = (tick_activity < activity_threshold).astype(float)
    out["sell_flow_flag"] = (cum_return < 0).astype(float)

    return out


def generate_signals(df, hora_entrada, lookback_horas, quantil_actividad, hold_bars):
    ind = indicators(df, hora_entrada, lookback_horas, quantil_actividad, hold_bars)

    is_entry_hour = ind["hour"] == hora_entrada

    valid = ind["tick_activity"].notna() & ind["activity_threshold"].notna() & ind["cum_return"].notna()

    entries = (
        is_entry_hour
        & valid
        & (ind["illiquid_flag"] > 0.5)
        & (ind["sell_flow_flag"] > 0.5)
    ).fillna(False)

    entries = entries.astype(bool)

    # Salida fija tras hold_bars barras desde cada entrada
    exit_idx = np.zeros(len(df), dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits