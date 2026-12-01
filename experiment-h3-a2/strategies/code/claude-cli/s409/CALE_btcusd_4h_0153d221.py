import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (2, 8, "int"),
    "drop_pct": (0.3, 4.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, lookback_bars, drop_pct, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las ultimas lookback_bars barras (ya cerradas)
    friday_segment_return = close.pct_change(lookback_bars) * 100.0

    # Posicion del cierre dentro del rango de las ultimas 30 barras
    roll_high = high.rolling(30).max()
    roll_low = low.rolling(30).min()
    range_30 = roll_high - roll_low
    close_pos_in_range = (close - roll_low) / range_30.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["friday_segment_return"] = friday_segment_return
    out["close_pos_in_range"] = close_pos_in_range
    out["roll_high_30"] = roll_high
    out["roll_low_30"] = roll_low
    return out


def generate_signals(df, lookback_bars, drop_pct, hold_bars):
    close = df["close"]
    ind = indicators(df, lookback_bars, drop_pct, hold_bars)

    friday_segment_return = ind["friday_segment_return"]
    close_pos_in_range = ind["close_pos_in_range"]

    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    dow = pd.Series(dow, index=df.index)

    is_sunday = dow == 6
    is_first_sunday_bar = is_sunday & (dow.shift(1) != 6)

    weak_friday = (friday_segment_return < -drop_pct) & (close_pos_in_range < 0.5)

    # La condicion de viernes debil se evalua sobre la barra previa a la entrada
    # (la ultima barra cerrada del tramo del viernes), nunca con datos futuros.
    weak_friday_prev = weak_friday.shift(1).fillna(False)

    entries = is_first_sunday_bar & weak_friday_prev

    # Cierre de referencia del jueves: ultimo cierre antes de que empiece
    # el tramo evaluado del viernes (shift adicional de lookback_bars+1
    # respecto a la barra de entrada), propagado hacia adelante sin usar
    # informacion futura.
    thursday_close_ref = close.shift(lookback_bars + 1).ffill()

    entries = entries.fillna(False)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx_pos = None

    close_vals = close.values
    thursday_ref_vals = thursday_close_ref.values
    entries_vals = entries.values
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (not np.isnan(thursday_ref_vals[entry_idx_pos])) and (
                close_vals[i] >= thursday_ref_vals[entry_idx_pos]
            )
            if bars_held >= hold_bars or recovered:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_idx_pos = None
        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_held = 0
            entry_idx_pos = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits