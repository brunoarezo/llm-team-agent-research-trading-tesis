import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (0.8, 2.5, "float"),
    "k_neutro": (0.2, 1.5, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, n_atr, k_exp, k_neutro, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    range2 = pd.concat(
        [high, high.shift(1)], axis=1
    ).max(axis=1) - pd.concat([low, low.shift(1)], axis=1).min(axis=1)

    net_move = (close - close.shift(2)).abs()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range2"] = range2
    out["net_move"] = net_move
    out["range_current"] = high - low
    out["expansion_ratio"] = range2 / atr
    out["neutrality_ratio"] = net_move / atr
    return out


def generate_signals(df, n_atr, k_exp, k_neutro, hold_max):
    ind = indicators(df, n_atr, k_exp, k_neutro, hold_max)

    atr = ind["atr"]
    range2 = ind["range2"]
    net_move = ind["net_move"]
    range_current = ind["range_current"]

    valid = atr.notna() & range2.notna() & net_move.notna()

    trigger = valid & (range2 > k_exp * atr) & (net_move < k_neutro * atr)

    # La entrada se ejecuta en la apertura de la barra siguiente al disparo.
    entries = trigger.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    hold_max_i = int(hold_max)

    for i in range(n):
        if not in_position:
            if entries.iat[i]:
                in_position = True
                entry_idx = i
            continue

        # Ya en posición: evaluar condiciones de salida sobre la barra actual.
        bars_held = i - entry_idx
        vol_normalized = (
            atr.iat[i] == atr.iat[i]  # not NaN
            and range_current.iat[i] == range_current.iat[i]
            and range_current.iat[i] < atr.iat[i]
        )
        time_out = bars_held >= hold_max_i

        if vol_normalized or time_out:
            exits.iat[i] = True
            in_position = False
            entry_idx = -1
            # Permite que la misma barra dispare una nueva entrada si corresponde.
            if entries.iat[i]:
                in_position = True
                entry_idx = i

    return entries, exits