import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ext": (8, 32, "int"),
    "ext_min": (0.02, 0.07, "float"),
    "act_max": (0.6, 1.0, "float"),
    "n_act": (3, 8, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, n_ext, ext_min, act_max, n_act, hold_bars):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de high de las n_ext barras cerradas previas (excluye la actual)
    prev_high_max = high.shift(1).rolling(window=n_ext, min_periods=n_ext).max()

    # Extensión bajista acumulada respecto a ese máximo previo
    ext = close / prev_high_max - 1.0

    # Actividad de tics (proxy: volumen) reciente vs referencia
    n_ref = n_act
    act_recent = volume.shift(1).rolling(window=n_act, min_periods=n_act).mean()
    act_ref = volume.shift(1 + n_act).rolling(window=n_ref, min_periods=n_ref).mean()
    act = act_recent / act_ref

    out = pd.DataFrame(index=df.index)
    out["prev_high_max"] = prev_high_max
    out["ext"] = ext
    out["act_recent"] = act_recent
    out["act_ref"] = act_ref
    out["act"] = act
    return out


def generate_signals(df, n_ext, ext_min, act_max, n_act, hold_bars):
    ind = indicators(df, n_ext, ext_min, act_max, n_act, hold_bars)
    close = df["close"]
    low = df["low"]

    ext = ind["ext"]
    act = ind["act"]
    prev_high_max = ind["prev_high_max"]

    cond_ext = ext < -ext_min
    cond_act = act < act_max
    cond_close_above_low = close > low

    entries = (cond_ext & cond_act & cond_close_above_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]

    close_vals = close.values
    prev_high_max_vals = prev_high_max.values
    ext_vals = ext.values

    for i in entry_idx:
        ext_i = ext_vals[i]
        phm_i = prev_high_max_vals[i]
        if np.isnan(ext_i) or np.isnan(phm_i):
            continue

        rec_frac_fixed = 0.5  # fracción fija de recuperación objetivo
        target_price = phm_i * (1.0 + ext_i * (1.0 - rec_frac_fixed))

        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > target_price:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits