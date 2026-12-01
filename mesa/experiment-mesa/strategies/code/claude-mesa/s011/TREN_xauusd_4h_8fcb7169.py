import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_floor": (26, 34, "int"),
    "hold_max": (16, 24, "int"),
    "stop_atr": (2.0, 2.6, "float"),
}


def indicators(df, w_floor, hold_max, stop_atr):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Suelo movil: minimo de low en las w_floor barras cerradas anteriores a t.
    floor_t = low.shift(1).rolling(window=w_floor, min_periods=w_floor).min()

    # ATR(14) clasico, usando solo informacion hasta t.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    floor_rising = floor_t > floor_t.shift(1)

    out = pd.DataFrame(
        {
            "floor_t": floor_t,
            "atr14": atr14,
            "floor_rising": floor_rising.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_floor, hold_max, stop_atr):
    ind = indicators(df, w_floor, hold_max, stop_atr)
    floor_t = ind["floor_t"]
    atr14 = ind["atr14"]
    close = df["close"]
    n = len(df)

    floor_rising = (floor_t > floor_t.shift(1)).fillna(False)

    # Racha fijada en 3 barras: las ultimas 3 (t-2,t-1,t) suben el suelo
    # y en t-3 NO subia -> inicio de racha, una entrada por racha.
    streak3 = (
        floor_rising
        & floor_rising.shift(1).fillna(False)
        & floor_rising.shift(2).fillna(False)
    )
    streak_start = streak3 & (~floor_rising.shift(3).fillna(False))

    is_midnight = df.index.hour == 0
    is_4am = df.index.hour == 4

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    streak_start_vals = streak_start.to_numpy()
    floor_rising_vals = floor_rising.to_numpy()
    floor_t_vals = floor_t.to_numpy()
    close_vals = close.to_numpy()
    atr14_vals = atr14.to_numpy()
    is_midnight_vals = is_midnight if isinstance(is_midnight, np.ndarray) else is_midnight.to_numpy()
    is_4am_vals = is_4am if isinstance(is_4am, np.ndarray) else is_4am.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    pending_signal = False  # senal valida en 00:00 esperando confirmacion a las 04:00

    for t in range(n):
        if in_position:
            # Evaluar salida al cierre de barra, nunca en 00:00 (se liquida a las 04:00)
            if not is_midnight_vals[t]:
                primary_exit = (
                    not np.isnan(floor_t_vals[t])
                    and not np.isnan(floor_t_vals[t - 1] if t - 1 >= 0 else np.nan)
                    and floor_t_vals[t] < floor_t_vals[t - 1]
                )
                time_exit = (t - entry_idx) >= hold_max
                stop_level = entry_price - stop_atr * entry_atr if not np.isnan(entry_atr) else np.nan
                stop_exit = (not np.isnan(stop_level)) and (close_vals[t] < stop_level)

                if primary_exit or time_exit or stop_exit:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    entry_price = np.nan
                    entry_atr = np.nan
            continue

        # Buscar entrada
        if pending_signal:
            # Confirmar a las 04:00 solo si la condicion sigue siendo cierta
            if is_4am_vals[t] and floor_rising_vals[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_vals[t]
                entry_atr = atr14_vals[t - 1] if t - 1 >= 0 else np.nan
            pending_signal = False
            continue

        if streak_start_vals[t]:
            if is_midnight_vals[t]:
                pending_signal = True
            else:
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_vals[t]
                entry_atr = atr14_vals[t - 1] if t - 1 >= 0 else np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s