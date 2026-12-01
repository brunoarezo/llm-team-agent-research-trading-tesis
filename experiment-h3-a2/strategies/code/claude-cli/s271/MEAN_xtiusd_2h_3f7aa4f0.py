import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, k_atr, vol_n, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - prev_close
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()

    is_capitulation = (bar_return < -k_atr * atr) & (volume > vol_mult * vol_avg)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["vol_avg"] = vol_avg
    out["is_capitulation"] = is_capitulation.astype(float)
    out["low"] = low
    out["high"] = high
    return out


def generate_signals(df, atr_n, k_atr, vol_n, vol_mult, hold_max):
    ind = indicators(df, atr_n, k_atr, vol_n, vol_mult, hold_max)
    n = len(df)
    low = df["low"]
    high = df["high"]

    is_cap = ind["is_capitulation"].fillna(0).astype(bool).to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()

    entries = np.zeros(n, dtype=bool)

    # Barra de capitulacion candidata en t-1 o t-2; confirmacion en t (barra actual, ya cerrada)
    for t in range(2, n):
        confirmed = False
        for lag in (1, 2):
            cap_idx = t - lag
            if cap_idx < 0:
                continue
            if not is_cap[cap_idx]:
                continue
            # confirmacion: el minimo de t no es inferior al minimo de la barra de capitulacion
            if low_arr[t] >= low_arr[cap_idx]:
                confirmed = True
                break
        entries[t] = confirmed

    entries = pd.Series(entries, index=df.index)

    # Salida: cierre supera el maximo de la barra de capitulacion que origino la entrada,
    # o por tiempo (hold_max barras) tras la entrada, lo que ocurra antes.
    exits = np.zeros(n, dtype=bool)
    close_arr = df["close"].to_numpy()

    in_position = False
    target_high = np.nan
    bars_in_pos = 0

    for t in range(n):
        if in_position:
            bars_in_pos += 1
            if close_arr[t] > target_high or bars_in_pos >= hold_max:
                exits[t] = True
                in_position = False
                target_high = np.nan
                bars_in_pos = 0

        if not in_position and entries.iloc[t]:
            # determinar la barra de capitulacion que confirmo esta entrada (la mas reciente)
            cap_idx = None
            for lag in (1, 2):
                ci = t - lag
                if ci >= 0 and is_cap[ci] and low_arr[t] >= low_arr[ci]:
                    cap_idx = ci
                    break
            if cap_idx is not None:
                in_position = True
                target_high = high_arr[cap_idx]
                bars_in_pos = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits