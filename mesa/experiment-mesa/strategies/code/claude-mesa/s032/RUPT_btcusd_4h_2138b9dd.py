import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (15, 45, "int"),
    "q_hi": (0.70, 0.90, "float"),
    "v_mult": (1.0, 2.0, "float"),
    "hold_max": (3, 6, "int"),
}


def _hour_volume_median(volume, hour, window=20):
    """Mediana de volumen de las ultimas `window` barras con la misma hora
    de bróker que la barra actual, SIN incluir la barra actual (shift(1))."""
    hour_series = pd.Series(hour, index=volume.index)
    result = pd.Series(np.nan, index=volume.index, dtype=float)
    for h, idx in hour_series.groupby(hour_series).groups.items():
        sub = volume.loc[idx]
        med = sub.rolling(window=window, min_periods=window).median().shift(1)
        result.loc[idx] = med
    return result


def indicators(df, N, q_hi, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    # Cuantil alto y mediana de los cierres de las N barras PREVIAS (excluye la actual).
    roll_q_hi = close.rolling(window=N, min_periods=N).quantile(q_hi).shift(1)
    roll_median = close.rolling(window=N, min_periods=N).median().shift(1)

    # Norma horaria de volumen: mediana de las 20 barras previas con la misma hora.
    vol_hour_median = _hour_volume_median(volume, hour, window=20)

    out = pd.DataFrame(index=df.index)
    out["roll_q_hi"] = roll_q_hi
    out["roll_median"] = roll_median
    out["vol_hour_median"] = vol_hour_median
    out["hour"] = hour
    out["vol_ratio"] = volume / vol_hour_median
    return out


def generate_signals(df, N, q_hi, v_mult, hold_max):
    ind = indicators(df, N, q_hi, v_mult, hold_max)
    close = df["close"]
    volume = df["volume"]
    hour = ind["hour"]

    operable = hour != 0

    # (1) Evento de precio: primera conquista del cuantil alto.
    price_event = close > ind["roll_q_hi"]
    price_event = price_event.fillna(False)
    price_event_prev = price_event.shift(1).fillna(False)
    first_conquest = price_event & (~price_event_prev)

    # (2) Ratificación por volumen contra la norma horaria.
    vol_ratify = volume > (v_mult * ind["vol_hour_median"])
    vol_ratify = vol_ratify.fillna(False)

    raw_signal = (operable & first_conquest & vol_ratify).to_numpy()

    n = len(df)
    close_arr = close.to_numpy()
    median_arr = ind["roll_median"].to_numpy()
    hour_arr = hour.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    last_signal_idx = -10 ** 6  # para la compuerta de re-armado
    position_open = False
    entry_idx = -1

    for i in range(n):
        # --- posible salida de una posición abierta (solo en barras operables) ---
        if position_open and hour_arr[i] != 0:
            bars_held = i - entry_idx
            cond_a = bars_held >= hold_max
            med = median_arr[i]
            cond_b = (not np.isnan(med)) and (close_arr[i] < med)
            if cond_a or cond_b:
                exits[i] = True
                position_open = False

        # --- posible entrada (solo sin posición abierta y con compuerta de re-armado) ---
        if (not position_open) and raw_signal[i]:
            if (i - last_signal_idx) > 3:
                entries[i] = True
                last_signal_idx = i
                position_open = True
                entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s