import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_floor": (15, 40, "int"),
    "streak_up": (2, 5, "int"),
    "hold_max": (8, 24, "int"),
    "stop_atr": (1.5, 3.0, "float"),
}


def indicators(df, w_floor, streak_up, hold_max, stop_atr):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Minimo movil (suelo) calculado SOLO con barras cerradas anteriores a t:
    # usamos rolling sobre low y lo desplazamos una barra para excluir la barra actual.
    floor = low.rolling(window=w_floor, min_periods=w_floor).min().shift(1)

    floor_rising = floor > floor.shift(1)

    # Racha de barras consecutivas con floor subiendo
    streak = floor_rising.astype(float)
    streak_group = (~floor_rising).cumsum()
    streak_count = streak.groupby(streak_group).cumsum()
    streak_count = streak_count.where(floor_rising, 0.0)

    # ATR(14) clasico, usando solo informacion pasada (shift(1) al final para usar el ATR previo a la entrada)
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
    atr_prev = atr14.shift(1)

    out = pd.DataFrame(
        {
            "floor": floor,
            "floor_rising": floor_rising.astype(float),
            "streak_count": streak_count,
            "atr14": atr14,
            "atr_prev": atr_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_floor, streak_up, hold_max, stop_atr):
    ind = indicators(df, w_floor, streak_up, hold_max, stop_atr)
    floor = ind["floor"]
    floor_rising = ind["floor_rising"] > 0.5
    streak_count = ind["streak_count"]
    atr_prev = ind["atr_prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.to_series().dt.hour.eq(0).to_numpy()

    # Inicio de racha: streak_count llega exactamente a streak_up en la barra t
    # (es decir, en t-1 no se cumplia la condicion acumulada de streak_up).
    streak_arr = streak_count.to_numpy()
    floor_valid = floor.notna().to_numpy()

    raw_signal = np.zeros(n, dtype=bool)
    for i in range(n):
        if not floor_valid[i]:
            continue
        if streak_arr[i] >= streak_up:
            # Solo marcar el inicio de racha: la barra anterior no cumplia streak_up
            if i == 0:
                continue
            if streak_arr[i - 1] >= streak_up:
                continue
            raw_signal[i] = True

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    entry_atr = np.nan
    pending_signal = False  # senal valida en barra de 00:00, esperando 04:00

    close_arr = df["close"].to_numpy()
    floor_arr = floor.to_numpy()
    atr_prev_arr = atr_prev.to_numpy()

    for i in range(n):
        if not in_position:
            fire = False
            if pending_signal:
                # Reevaluar condicion en la barra actual (04:00): debe seguir siendo cierta
                if floor_valid[i] and streak_arr[i] >= streak_up:
                    fire = True
                pending_signal = False
            elif raw_signal[i]:
                if is_midnight[i]:
                    pending_signal = True
                else:
                    fire = True

            if fire:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_atr = atr_prev_arr[i]
        else:
            bars_held = i - entry_idx
            floor_falling = False
            if floor_valid[i] and not np.isnan(floor_arr[i - 1] if i - 1 >= 0 else np.nan):
                floor_falling = floor_arr[i] < floor_arr[i - 1]

            stop_hit = False
            if not np.isnan(entry_atr):
                stop_level = entry_price - stop_atr * entry_atr
                stop_hit = close_arr[i] < stop_level

            time_hit = bars_held >= hold_max

            should_exit = floor_falling or stop_hit or time_hit

            if should_exit:
                if is_midnight[i]:
                    # Postergar liquidacion a la siguiente barra operable (04:00)
                    continue
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_price = 0.0
                    entry_atr = np.nan

    return entries, exits