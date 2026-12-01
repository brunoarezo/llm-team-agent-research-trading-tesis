import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_box": (20, 60, "int"),
    "frac": (0.55, 0.90, "float"),
    "stop_atr": (0.6, 2.2, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, w_box, frac, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Caja de las w_box barras PREVIAS a la actual (no incluye la barra actual)
    hi_box = high.shift(1).rolling(window=w_box, min_periods=w_box).max()
    lo_box = low.shift(1).rolling(window=w_box, min_periods=w_box).min()
    box_width = hi_box - lo_box

    # Posición del cierre actual dentro de la caja previa, normalizada por la anchura
    depth_from_top = hi_box - close
    depth_frac = depth_from_top / box_width.replace(0.0, np.nan)

    # Condición ordinal constante: el low actual no perfora el suelo de la caja previa
    holds_floor = low > lo_box

    # ATR14 clásico (Wilder simplificado con media móvil simple), solo con datos pasados
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Objetivo de retorno al punto medio de la caja (valores continuos de referencia)
    mid_box = hi_box - 0.5 * box_width

    out = pd.DataFrame(index=df.index)
    out["hi_box"] = hi_box
    out["lo_box"] = lo_box
    out["box_width"] = box_width
    out["depth_frac"] = depth_frac
    out["holds_floor"] = holds_floor
    out["atr14"] = atr14
    out["mid_box"] = mid_box
    return out


def generate_signals(df, w_box, frac, stop_atr, hold_max):
    ind = indicators(df, w_box, frac, stop_atr, hold_max)

    close = df["close"]
    low = df["low"]
    hi_box = ind["hi_box"]
    box_width = ind["box_width"]
    depth_frac = ind["depth_frac"]
    holds_floor = ind["holds_floor"]
    atr14 = ind["atr14"]

    idx = df.index
    n = len(idx)

    # Barras operables: hora distinta de 00:00
    if hasattr(idx, "hour"):
        operable = pd.Series(idx.hour != 0, index=idx)
    else:
        operable = pd.Series(True, index=idx)

    valid_box = box_width > 0

    entry_cond = (
        operable
        & valid_box
        & (depth_frac >= frac)
        & holds_floor
    ).fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    hi_box_arr = hi_box.to_numpy()
    box_width_arr = box_width.to_numpy()
    atr14_arr = atr14.to_numpy()
    entry_cond_arr = entry_cond.to_numpy()
    operable_arr = operable.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan
    bars_held_operable = 0

    for i in range(n):
        if in_position:
            # La salida nunca se evalúa/ejecuta en una barra no operable (00:00);
            # se difiere a la siguiente barra operable.
            if operable_arr[i]:
                bars_held_operable += 1
                c = close_arr[i]
                hit_target = c >= target_price
                hit_stop = c <= stop_price
                hit_time = bars_held_operable >= hold_max

                if hit_target or hit_stop or hit_time:
                    exits_arr[i] = True
                    in_position = False
                    entry_price = np.nan
                    target_price = np.nan
                    stop_price = np.nan
                    bars_held_operable = 0
        else:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                frozen_hi = hi_box_arr[i]
                frozen_width = box_width_arr[i]
                target_price = frozen_hi - 0.5 * frozen_width
                a = atr14_arr[i]
                stop_price = entry_price - stop_atr * a if not np.isnan(a) else -np.inf
                bars_held_operable = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits