import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.10, 0.45, "float"),
    "k": (0.3, 1.5, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (4, 12, "int"),
    "stop_k": (0.2, 1.0, "float"),
}


def _asian_session_levels(df, k):
    """Calcula, para cada barra, el max/min del rango asiático (00:00-06:00 UTC)
    del día en curso, disponible solo desde la primera barra tras las 06:00 UTC.
    También calcula el ATR aproximado (media de rangos H-L) con ventana fija
    de 24 barras, usada como referencia de volatilidad."""
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    is_asia = (hour >= 0) & (hour < 6)

    hl_range = df["high"] - df["low"]

    # max/min acumulado del rango asiático del día en curso, calculado solo
    # con barras asiáticas YA CERRADAS (sin usar la barra actual si es asiática
    # incompleta: usamos el propio high/low de la barra, que ya está cerrada
    # en el momento en que se materializa la fila).
    asia_high = df["high"].where(is_asia)
    asia_low = df["low"].where(is_asia)

    day_codes = pd.Series(day.values, index=idx)
    grp_high = asia_high.groupby(day_codes).cummax()
    grp_low = asia_low.groupby(day_codes).cummin()

    # Propagamos hacia adelante dentro del mismo día: una vez terminada la
    # sesión asiática (hour >= 6), el valor se mantiene fijo con el último
    # cierre acumulado de las barras asiáticas (00:00-05:59), sin mirar nada
    # posterior a las 06:00.
    grp_high = grp_high.groupby(day_codes).ffill()
    grp_low = grp_low.groupby(day_codes).ffill()

    max_asia = grp_high
    min_asia = grp_low

    return max_asia, min_asia, hl_range


def indicators(df, q, k, ma_n, hold_bars, stop_k):
    max_asia, min_asia, hl_range = _asian_session_levels(df, k)

    asia_range = max_asia - min_asia
    mid_asia = min_asia + 0.5 * asia_range
    lower_q_level = min_asia + q * asia_range

    # ATR aproximado: media móvil de rangos H-L de las últimas 24 barras (1h),
    # solo con datos pasados/actuales (rolling estándar, sin center).
    atr_approx = hl_range.rolling(window=24, min_periods=24).mean()

    ma_close = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()

    hour = df.index.hour
    is_first_post_asia = (hour == 6)

    out = pd.DataFrame(index=df.index)
    out["max_asia"] = max_asia
    out["min_asia"] = min_asia
    out["asia_range"] = asia_range
    out["mid_asia"] = mid_asia
    out["lower_q_level"] = lower_q_level
    out["atr_approx"] = atr_approx
    out["ma_close"] = ma_close
    out["is_first_post_asia"] = is_first_post_asia
    out["stop_level"] = min_asia - stop_k * asia_range
    return out


def generate_signals(df, q, k, ma_n, hold_bars, stop_k):
    ind = indicators(df, q, k, ma_n, hold_bars, stop_k)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close = df["close"].to_numpy()
    is_first_post_asia = ind["is_first_post_asia"].to_numpy()
    lower_q_level = ind["lower_q_level"].to_numpy()
    asia_range = ind["asia_range"].to_numpy()
    atr_approx = ind["atr_approx"].to_numpy()
    ma_close = ind["ma_close"].to_numpy()
    mid_asia = ind["mid_asia"].to_numpy()
    stop_level = ind["stop_level"].to_numpy()

    valid_asia = ~np.isnan(asia_range) & (asia_range > 0)
    valid_atr = ~np.isnan(atr_approx)
    valid_ma = ~np.isnan(ma_close)

    cond_entry_base = (
        is_first_post_asia
        & valid_asia
        & valid_atr
        & valid_ma
        & (close <= lower_q_level)
        & (asia_range >= k * atr_approx)
        & (close > ma_close)
    )

    in_position = False
    entry_bar = -1
    entry_mid = np.nan
    entry_stop = np.nan

    for t in range(n):
        if not in_position:
            if cond_entry_base[t]:
                entries[t] = True
                in_position = True
                entry_bar = t
                entry_mid = mid_asia[t]
                entry_stop = stop_level[t]
        else:
            bars_held = t - entry_bar
            hit_target = (not np.isnan(entry_mid)) and (close[t] >= entry_mid)
            hit_time = bars_held >= hold_bars
            hit_stop = (not np.isnan(entry_stop)) and (close[t] < entry_stop)

            if hit_target or hit_time or hit_stop:
                exits[t] = True
                in_position = False
                entry_bar = -1
                entry_mid = np.nan
                entry_stop = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits