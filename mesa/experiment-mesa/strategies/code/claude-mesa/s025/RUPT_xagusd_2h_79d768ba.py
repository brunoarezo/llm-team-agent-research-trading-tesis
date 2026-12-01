import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (20, 55, "int"),
    "buf_atr": (0.25, 0.75, "float"),
    "hold_bars": (8, 34, "int"),
}

HOUR_START = 10
HOUR_END = 22


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, k, buf_atr, hold_bars):
    high = df["high"]
    close = df["close"]

    # M(t) = max(high[t-k..t-1]) -> solo información pasada
    m = high.shift(1).rolling(window=k, min_periods=k).max()

    tr = _true_range(df)
    atr = tr.rolling(window=24, min_periods=24).mean()
    # ATR(24) hasta t-1 (no incluye la barra actual)
    atr_prev = atr.shift(1)

    upper_band = m + buf_atr * atr_prev
    lower_band_ref = m - buf_atr * atr_prev  # referencia informativa, no la de salida real (que usa M congelado en entrada)

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["M"] = m
    out["ATR"] = atr_prev
    out["upper_band"] = upper_band
    out["lower_band_ref"] = lower_band_ref
    out["hour"] = hour
    out["in_window"] = (hour >= HOUR_START) & (hour <= HOUR_END)
    out["breakout_raw"] = close > upper_band

    return out


def generate_signals(df, k, buf_atr, hold_bars):
    n = len(df)
    close = df["close"].values
    high = df["high"].values

    ind = indicators(df, k, buf_atr, hold_bars)
    m_arr = ind["M"].values
    atr_arr = ind["ATR"].values
    in_window = ind["in_window"].values
    hour = ind["hour"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_idx = -1
    m_entry = np.nan
    atr_entry = np.nan
    operable_count_since_entry = 0

    for t in range(n):
        if np.isnan(m_arr[t]) or np.isnan(atr_arr[t]):
            continue

        is_operable = hour[t] != 0

        if position_open:
            # contar barras operables desde la entrada (sin contar la propia entrada)
            if is_operable:
                operable_count_since_entry += 1

            breakout_level_entry = m_entry - buf_atr * atr_entry
            exit_condition = (close[t] < breakout_level_entry) or (
                operable_count_since_entry >= hold_bars
            )

            if exit_condition:
                if is_operable:
                    exits[t] = True
                    position_open = False
                    entry_idx = -1
                    m_entry = np.nan
                    atr_entry = np.nan
                    operable_count_since_entry = 0
                # si no es operable (hour==0), no se cierra aqui;
                # se posterga hasta la primera barra operable siguiente,
                # donde exit_condition seguira siendo verdadera (hold ya alcanzado
                # o el precio sigue por debajo del nivel congelado) y se cerrara.
            continue

        # no hay posicion abierta: evaluar entrada
        if not position_open:
            breakout_raw = close[t] > (m_arr[t] + buf_atr * atr_arr[t])
            if breakout_raw and in_window[t]:
                entries[t] = True
                position_open = True
                entry_idx = t
                m_entry = m_arr[t]
                atr_entry = atr_arr[t]
                operable_count_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s