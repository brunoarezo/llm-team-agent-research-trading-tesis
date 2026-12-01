import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_k": (0.5, 2.5, "float"),
    "last_n": (5, 40, "int"),
    "trend_n": (10, 100, "int"),
    "stop_k": (0.1, 1.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_masks(df):
    hour = df.index.hour
    asia_mask = (hour >= 0) & (hour <= 7)
    europe_mask = (hour >= 8) & (hour <= 12)
    return asia_mask, europe_mask


def indicators(df, range_k, last_n, trend_n, stop_k, hold_bars):
    idx = df.index
    day = pd.Series(idx.date, index=idx)

    asia_mask, europe_mask = _session_masks(df)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo/mínimo asiático acumulado dentro del día, solo en barras asiáticas.
    asia_high_running = high.where(asia_mask).groupby(day).cummax()
    asia_low_running = low.where(asia_mask).groupby(day).cummin()

    # El valor "materializado" del día es el último cummax/cummin visto durante
    # la ventana asiática; se propaga hacia adelante (ffill) dentro del mismo día
    # para que las barras europeas del mismo día lo usen ya fijado, sin mirar
    # al futuro (solo se usa lo ocurrido en barras ya cerradas).
    asia_high_by_day = asia_high_running.groupby(day).ffill()
    asia_low_by_day = asia_low_running.groupby(day).ffill()

    asia_high = asia_high_by_day.groupby(day).ffill()
    asia_low = asia_low_by_day.groupby(day).ffill()

    asia_range = asia_high - asia_low

    # Valor final del rango asiático del día (el que queda fijado tras la última
    # barra asiática): se toma el último valor no nulo dentro de cada día y se
    # propaga hacia adelante dentro del mismo día únicamente.
    asia_range_final_by_day = asia_range.groupby(day).ffill()

    # Mediana de los asia_range finales de los last_n días previos (excluyendo
    # el día en curso). Para ello se construye una serie por día con el valor
    # final de asia_range de cada día (último valor observado ese día) y se
    # calcula una mediana móvil desplazada un día.
    daily_final_range = asia_range_final_by_day.groupby(day).last()
    daily_median_prev = daily_final_range.rolling(
        window=last_n, min_periods=max(2, last_n // 2)
    ).median().shift(1)
    # Se mapea de vuelta a la granularidad intradía.
    median_asia_range_prev = day.map(daily_median_prev)

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=idx)
    out["asia_high"] = asia_high
    out["asia_low"] = asia_low
    out["asia_range"] = asia_range_final_by_day
    out["median_asia_range_prev"] = median_asia_range_prev
    out["sma_trend"] = sma_trend
    out["europe_window"] = europe_mask
    out["asia_window"] = asia_mask
    out["stop_level"] = asia_high - stop_k * asia_range_final_by_day
    return out


def generate_signals(df, range_k, last_n, trend_n, stop_k, hold_bars):
    ind = indicators(df, range_k, last_n, trend_n, stop_k, hold_bars)
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    close = df["close"]

    europe_window = ind["europe_window"]
    asia_high = ind["asia_high"]
    asia_range = ind["asia_range"]
    median_prev = ind["median_asia_range_prev"]
    sma_trend = ind["sma_trend"]
    stop_level = ind["stop_level"]

    breakout_cond = (
        europe_window
        & (close > asia_high)
        & (asia_range < range_k * median_prev)
        & (close > sma_trend)
        & asia_high.notna()
        & median_prev.notna()
        & sma_trend.notna()
    )

    # Solo la primera ruptura del día cuenta como entrada.
    already_broken_today = breakout_cond.groupby(day).cumsum()
    first_breakout_today = breakout_cond & (already_broken_today == 1)

    entries = first_breakout_today.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())

    hour = idx.hour
    minute = idx.minute if hasattr(idx, "minute") else np.zeros(n)

    day_values = day.to_numpy()

    for pos in entry_positions:
        entry_day = day_values[pos]
        exit_pos = None

        # (c) límite por barras desde la entrada
        max_pos_by_hold = min(pos + hold_bars, n - 1)

        # recorrer desde la barra siguiente a la entrada
        for j in range(pos + 1, n):
            if day_values[j] != entry_day:
                # cambió el día: cerrar en la última barra del día anterior
                exit_pos = j - 1
                break
            cond_stop = close.iloc[j] < stop_level.iloc[pos]
            cond_hold = j >= max_pos_by_hold
            if cond_stop or cond_hold:
                exit_pos = j
                break
        else:
            exit_pos = n - 1

        if exit_pos is not None and exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits