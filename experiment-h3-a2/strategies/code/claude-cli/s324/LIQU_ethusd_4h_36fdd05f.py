import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "p_baja": (10.0, 50.0, "float"),
    "n_ret": (2, 12, "int"),
    "hold_max": (6, 20, "int"),
}


def indicators(df, n_vol, p_baja, n_ret, hold_max):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 5=sabado, 6=domingo
    is_weekend = pd.Series((dow == 5) | (dow == 6), index=idx)

    vol_rank = df["volume"].rolling(n_vol, min_periods=n_vol).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    close_ret = df["close"] - df["close"].shift(n_ret)

    out = pd.DataFrame(index=idx)
    out["is_weekend"] = is_weekend.astype(float)
    out["vol_percentile"] = vol_rank
    out["close_change_n_ret"] = close_ret
    out["hold_max"] = float(hold_max)
    out["p_baja"] = float(p_baja)
    return out


def generate_signals(df, n_vol, p_baja, n_ret, hold_max):
    idx = df.index
    dow = idx.dayofweek

    ind = indicators(df, n_vol, p_baja, n_ret, hold_max)

    is_weekend = (dow == 5) | (dow == 6)
    low_volume = ind["vol_percentile"] < p_baja
    pullback = ind["close_change_n_ret"] < 0

    entries = pd.Series(is_weekend & low_volume.values & pullback.values, index=idx)
    entries = entries.fillna(False)

    # salida: lunes (dow==0) -> primera barra disponible del lunes;
    # se controla además por hold_max barras en posición.
    is_monday = pd.Series(dow == 0, index=idx)

    exits = pd.Series(False, index=idx)
    in_position = False
    bars_held = 0
    entry_positions = np.where(entries.values)[0]
    entry_set = set(entry_positions.tolist())

    for i in range(len(idx)):
        if in_position:
            bars_held += 1
            if is_monday.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and i in entry_set:
            in_position = True
            bars_held = 0

    return entries, exits