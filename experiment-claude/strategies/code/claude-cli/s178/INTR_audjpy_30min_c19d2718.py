import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.0, 3.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hora_ini": (0, 23, "int"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, k_rango, k_vol, atr_n, hora_ini, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR: usamos el valor conocido HASTA la barra anterior
    # (shift(1)) para que el propio rango de la barra evaluada no infle
    # su propia referencia de volatilidad.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_baseline = atr.shift(1)

    # Volumen (tics) promedio de las atr_n barras previas, excluyendo la
    # barra evaluada.
    vol_ma = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_baseline = vol_ma.shift(1)

    bar_return = close / open_ - 1.0
    bar_range = high - low
    range_safe = bar_range.replace(0, np.nan)
    close_pos = (close - low) / range_safe

    ratio_range = bar_range / atr_baseline.replace(0, np.nan)
    ratio_vol = volume / vol_baseline.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    hour_diff = (hour - hora_ini) % 24
    in_asian_window = (hour_diff <= 6).astype(float)

    cap_condition = (
        (bar_return < 0)
        & (ratio_range > k_rango)
        & (ratio_vol > k_vol)
        & (close_pos <= (1.0 / 3.0))
        & (in_asian_window > 0)
    ).fillna(False)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_baseline": atr_baseline,
            "vol_baseline": vol_baseline,
            "bar_return": bar_return,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "ratio_range": ratio_range,
            "ratio_vol": ratio_vol,
            "hour": hour,
            "in_asian_window": in_asian_window,
            "cap_condition": cap_condition.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_rango, k_vol, atr_n, hora_ini, hold_bars):
    ind = indicators(df, k_rango, k_vol, atr_n, hora_ini, hold_bars)
    cap_condition = ind["cap_condition"].fillna(0.0).astype(bool).to_numpy()
    high = df["high"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    cap_high = np.nan
    entry_index = -1

    for i in range(n):
        # Entrada en la apertura de la barra i si la barra i-1 (ya cerrada)
        # cumplió la firma de capitulación. Solo si no hay posición abierta.
        if not in_position:
            if i >= 1 and cap_condition[i - 1]:
                entries[i] = True
                in_position = True
                entry_index = i
                cap_high = high[i - 1]

        # Evaluación de salida usando datos de la propia barra i (conocidos
        # en su cierre): ruptura del high de la barra de capitulación o
        # cumplimiento del plazo máximo de permanencia.
        if in_position:
            bars_since_entry = i - entry_index
            breach = high[i] > cap_high
            time_exit = bars_since_entry >= (hold_bars - 1)
            if breach or time_exit:
                exits[i] = True
                in_position = False
                cap_high = np.nan
                entry_index = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s