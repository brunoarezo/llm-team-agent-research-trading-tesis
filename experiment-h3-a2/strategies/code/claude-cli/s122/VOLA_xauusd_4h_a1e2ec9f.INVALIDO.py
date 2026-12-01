import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.5, 3.5, "float"),
    "vol_n": (5, 50, "int"),
    "vol_ratio": (0.3, 1.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def _core(df, atr_n, k_atr, vol_n, vol_ratio, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range / ATR (usa solo información hasta la barra actual)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Cambio de precio de la barra (cierre vs cierre previo)
    price_change = close - prev_close

    # Actividad de tics: media móvil de volumen y ratio contra ella
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio_val = volume / vol_avg

    # Barra extrema a la baja Y con actividad por debajo de su media
    extreme_drop = price_change < (-k_atr * atr)
    low_activity = volume < (vol_ratio * vol_avg)
    extreme_signal = (extreme_drop & low_activity).fillna(False)

    # Nivel de referencia: cierre inmediatamente anterior a la barra extrema
    target_level = prev_close.where(extreme_signal)

    return {
        "atr": atr,
        "price_change": price_change,
        "vol_avg": vol_avg,
        "vol_ratio_val": vol_ratio_val,
        "extreme_signal": extreme_signal,
        "target_level": target_level,
    }


def indicators(df, atr_n, k_atr, vol_n, vol_ratio, hold_bars):
    core = _core(df, atr_n, k_atr, vol_n, vol_ratio, hold_bars)
    out = pd.DataFrame(
        {
            "atr": core["atr"],
            "price_change": core["price_change"],
            "vol_avg": core["vol_avg"],
            "vol_ratio_val": core["vol_ratio_val"],
            "target_level": core["target_level"],
            "extreme_signal": core["extreme_signal"].astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_atr, vol_n, vol_ratio, hold_bars):
    core = _core(df, atr_n, k_atr, vol_n, vol_ratio, hold_bars)
    extreme_signal = core["extreme_signal"]
    target_level = core["target_level"]

    # Se entra en la barra siguiente a la barra extrema
    entries_raw = extreme_signal.shift(1).fillna(False).astype(bool)
    target_for_entry = target_level.shift(1)

    close_arr = df["close"].to_numpy()
    entries_arr = entries_raw.to_numpy()
    target_arr = target_for_entry.to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0
    current_target = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = (not np.isnan(current_target)) and (close_arr[i] > current_target)
            if hit_target or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            current_target = target_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits