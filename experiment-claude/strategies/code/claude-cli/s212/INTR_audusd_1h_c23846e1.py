import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_open_hour": (0, 23, "int"),
    "us_session_hours": (4, 14, "int"),
    "calm_lookback": (20, 120, "int"),
    "calm_pct": (10.0, 60.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, asia_open_hour, us_session_hours, calm_lookback, calm_pct, hold_bars):
    idx = df.index
    hour = pd.DatetimeIndex(idx).hour
    is_asia_open = pd.Series(hour == asia_open_hour, index=idx)

    # Retorno absoluto de la sesión americana previa: se toma como los
    # 'us_session_hours' tramos horarios inmediatamente anteriores a la barra
    # actual (solo pasado, sin adelantar información).
    us_open = df["open"].shift(us_session_hours)
    us_close = df["close"].shift(1)
    american_range_all = (us_close / us_open - 1.0).abs()

    # Solo tiene sentido evaluar esta métrica en la barra de apertura asiática
    american_range = american_range_all.where(is_asia_open)

    # Percentil histórico calculado SOLO con observaciones pasadas: se
    # desplaza un valor (shift(1)) antes de tomar la ventana móvil, de modo
    # que el umbral del día actual nunca incluye su propio dato.
    calm_series = american_range.dropna()
    calm_threshold_vals = (
        calm_series.shift(1)
        .rolling(window=calm_lookback, min_periods=calm_lookback)
        .quantile(calm_pct / 100.0)
    )

    calm_threshold = pd.Series(np.nan, index=idx)
    calm_threshold.loc[calm_threshold_vals.index] = calm_threshold_vals.values

    out = pd.DataFrame(index=idx)
    out["american_range"] = american_range
    out["calm_threshold"] = calm_threshold
    out["is_asia_open"] = is_asia_open.astype(float)
    return out


def generate_signals(df, asia_open_hour, us_session_hours, calm_lookback, calm_pct, hold_bars):
    ind = indicators(df, asia_open_hour, us_session_hours, calm_lookback, calm_pct, hold_bars)

    american_range = ind["american_range"]
    calm_threshold = ind["calm_threshold"]
    is_asia_open = ind["is_asia_open"] > 0.5

    condition = (
        is_asia_open
        & american_range.notna()
        & calm_threshold.notna()
        & (american_range < calm_threshold)
    )
    entries = condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits