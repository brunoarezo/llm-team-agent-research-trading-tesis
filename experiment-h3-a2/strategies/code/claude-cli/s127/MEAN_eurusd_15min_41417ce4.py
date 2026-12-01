import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 8, "int"),
    "atr_mult": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (0.5, 2.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, k, atr_mult, atr_n, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range / ATR (causal: solo usa la barra actual y anteriores)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Racha de cierres consecutivos a la baja (close[i] < close[i-1])
    down = close < prev_close
    grp = (down != down.shift(1)).cumsum()
    streak_raw = down.groupby(grp).cumcount() + 1
    streak = streak_raw.where(down, 0).astype(float)

    # Descenso acumulado en las últimas k barras (positivo si bajó)
    decline_k = close.shift(k) - close

    # Volumen de tics vs media de las últimas 50 barras cerradas (excluye la barra actual)
    vol_ma50 = volume.rolling(50).mean().shift(1)

    # Máximo (high) de las k barras previas a la barra actual -> nivel de reabsorción
    # si la entrada ocurriera en esta barra.
    resist_k = high.rolling(k).max().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "streak": streak,
            "decline_k": decline_k,
            "volume": volume,
            "vol_ma50": vol_ma50,
            "resist_k": resist_k,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_mult, atr_n, vol_mult, hold_max):
    ind = indicators(df, k, atr_mult, atr_n, vol_mult, hold_max)
    close = df["close"]

    cond_entry_raw = (
        (ind["streak"] >= k)
        & (ind["decline_k"] > atr_mult * ind["atr"])
        & (ind["volume"] > vol_mult * ind["vol_ma50"])
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    resist_vals = ind["resist_k"].values
    cond_vals = cond_entry_raw.values

    in_position = False
    bars_held = 0
    exit_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salida: reabsorción del desplazamiento (cierre supera el máximo
            # previo a la entrada) o límite de barras en la posición.
            if (close_vals[i] > exit_level) or (bars_held >= hold_max):
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                exit_level = np.nan
            continue

        if cond_vals[i] and not np.isnan(resist_vals[i]):
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            exit_level = resist_vals[i]

    return entries, exits