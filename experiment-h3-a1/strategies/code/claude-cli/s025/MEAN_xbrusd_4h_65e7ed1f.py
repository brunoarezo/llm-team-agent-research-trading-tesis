import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (40, 150, "int"),
    "p_ent": (0.05, 0.4, "float"),
    "p_sal": (0.55, 0.95, "float"),
    "hold_max": (8, 60, "int"),
}


def indicators(df, n_rango, p_ent, p_sal, hold_max):
    close = df["close"]

    # Cierre de la barra ya cerrada (sin usar la barra actual) para construir
    # el rango de las últimas n_rango barras sin fuga de información futura.
    ref_close = close.shift(1)

    roll_max = ref_close.rolling(n_rango, min_periods=n_rango).max()
    roll_min = ref_close.rolling(n_rango, min_periods=n_rango).min()
    rng = roll_max - roll_min
    rng_safe = rng.replace(0, np.nan)

    thr_ent = roll_min + p_ent * rng
    thr_sal = roll_min + p_sal * rng
    pct_rank = (ref_close - roll_min) / rng_safe

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["range"] = rng
    out["thr_ent"] = thr_ent
    out["thr_sal"] = thr_sal
    out["pct_rank"] = pct_rank
    return out


def generate_signals(df, n_rango, p_ent, p_sal, hold_max):
    ind = indicators(df, n_rango, p_ent, p_sal, hold_max)
    thr_ent = ind["thr_ent"]
    thr_sal = ind["thr_sal"]

    close = df["close"]
    prev_close = close.shift(1)
    prev_close2 = close.shift(2)

    raw_entry = (prev_close < thr_ent) & (prev_close > prev_close2)
    raw_entry = raw_entry.fillna(False)

    raw_exit_level = (close > thr_sal).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if raw_exit_level.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits