import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "r_min": (1.0, 3.0, "float"),
    "a_max": (0.2, 0.8, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 2.5, "float"),
}


def indicators(df, atr_period, r_min, a_max, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rango_rel = (high - low) / atr

    vol_ma = volume.rolling(50, min_periods=50).mean()
    act_rel = volume / vol_ma

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    mid = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "atr": atr,
            "rango_rel": rango_rel,
            "act_rel": act_rel,
            "close_pos": close_pos,
            "mid": mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, r_min, a_max, hold_max, stop_atr):
    ind = indicators(df, atr_period, r_min, a_max, hold_max, stop_atr)

    close = df["close"]
    low = df["low"]
    atr = ind["atr"]
    rango_rel = ind["rango_rel"]
    act_rel = ind["act_rel"]
    close_pos = ind["close_pos"]
    mid = ind["mid"]

    # Barra de rechazo mecanico: rango amplio frente al ATR, actividad
    # (volumen) deprimida frente a su media, y cierre en el tercio inferior
    # de su propio rango (el desplazamiento fue a la baja).
    signal_bar = (rango_rel > r_min) & (act_rel < a_max) & (close_pos < (1.0 / 3.0))
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    sig_arr = signal_bar.values
    close_arr = close.values
    low_arr = low.values
    atr_arr = atr.values
    mid_arr = mid.values

    in_position = False
    bars_held = 0
    ref_mid = np.nan
    ref_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close_arr[i] > ref_mid:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif close_arr[i] < ref_stop:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                ref_mid = np.nan
                ref_stop = np.nan
                continue

        if not in_position:
            if sig_arr[i] and not np.isnan(atr_arr[i]) and not np.isnan(mid_arr[i]):
                entries[i] = True
                in_position = True
                bars_held = 0
                ref_mid = mid_arr[i]
                ref_stop = low_arr[i] - stop_atr * atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits