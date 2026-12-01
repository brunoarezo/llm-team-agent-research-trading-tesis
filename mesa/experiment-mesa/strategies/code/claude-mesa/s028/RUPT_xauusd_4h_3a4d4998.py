import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "s": (10, 100, "int"),      # paso de la reticula en dolares (sugeridos 25, 50)
    "w": (5, 40, "int"),        # barras de contencion previas exigidas (sugeridos 14, 18, 22)
    "b": (0.0, 0.25, "float"),  # colchon de confirmacion en multiplos de ATR (sugeridos 0.01, 0.06, 0.12)
    "h": (2, 15, "int"),        # horizonte de tenencia en barras (sugeridos 5, 8)
}


def indicators(df, s, w, b, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True range y ATR calculado SOLO con informacion hasta t-1 (50 barras anteriores a t).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=50).mean().shift(1)

    # F = primera cifra de la reticula de paso s estrictamente por encima de close(t-1).
    F = s * np.floor(prev_close / s) + s

    # Contencion previa: maximo de los cierres de t-w..t-1, debe quedar por debajo de F.
    roll_max_prior = close.shift(1).rolling(window=w).max()

    # Firmeza del cierre dentro de su propio rango (tercio alto).
    rng = (high - low)
    safe_rng = rng.replace(0.0, np.nan)
    close_pos_frac = (close - low) / safe_rng

    cond1_margin = close - (F + b * atr)           # >0 si se conquisto la cifra con colchon
    cond2_flag = (roll_max_prior < F).astype(float)  # 1.0 si hubo contencion valida
    cond3_margin = close - (low + 0.67 * rng)        # >=0 si cerro en el tercio alto
    hour_ok = (df.index.hour != 0).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "grid_level_F": F,
            "roll_max_prior_close": roll_max_prior,
            "close_pos_frac": close_pos_frac,
            "cond1_margin": cond1_margin,
            "cond2_contencion": cond2_flag,
            "cond3_margin": cond3_margin,
            "hour_ok": hour_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, s, w, b, h):
    ind = indicators(df, s, w, b, h)

    close = df["close"]
    atr = ind["atr"]
    F = ind["grid_level_F"]

    cond1 = ind["cond1_margin"] > 0
    cond2 = ind["cond2_contencion"] > 0
    cond3 = ind["cond3_margin"] >= 0
    hour_ok = ind["hour_ok"] > 0

    entry_raw = (cond1 & cond2 & cond3 & hour_ok).fillna(False)

    n = len(df)
    hours = df.index.hour

    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_F = np.nan

    i = 0
    while i < n:
        if not in_position:
            if bool(entry_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_F = F.iloc[i]
            i += 1
        else:
            bars_held = i - entry_idx
            atr_i = atr.iloc[i]
            close_i = close.iloc[i]

            stop_hit = False
            if not np.isnan(atr_i) and not np.isnan(entry_F):
                stop_hit = close_i < (entry_F - 0.25 * atr_i)

            time_hit = bars_held >= h

            if stop_hit or time_hit:
                exit_i = i
                # Si la barra de liquidacion es la de 00:00, se pasa a la siguiente.
                if exit_i < n and hours[exit_i] == 0 and exit_i + 1 < n:
                    exit_i += 1
                exits.iloc[exit_i] = True
                in_position = False
                i = exit_i + 1
            else:
                i += 1

    return entries, exits