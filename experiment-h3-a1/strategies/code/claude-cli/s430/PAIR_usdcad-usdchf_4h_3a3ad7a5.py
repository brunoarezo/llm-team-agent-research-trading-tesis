import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zwin": (30, 250, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (6, 60, "int"),
    "z_stop": (3.0, 6.0, "float"),
}


def _common_ratio_z(df_a, df_b, zwin):
    """Alinea las dos series por índice común y calcula el z-score rodante
    del cociente de cierres, usando solo información hasta la barra actual."""
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = close_a / close_b
    roll_mean = ratio.rolling(window=zwin, min_periods=zwin).mean()
    roll_std = ratio.rolling(window=zwin, min_periods=zwin).std()
    z = (ratio - roll_mean) / roll_std

    return idx, ratio, roll_mean, roll_std, z


def indicators(df_a, df_b, zwin, z_entry, z_exit, max_hold, z_stop):
    idx, ratio, roll_mean, roll_std, z = _common_ratio_z(df_a, df_b, zwin)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["zscore"] = z
    out["entry_band"] = z_entry
    out["exit_band"] = z_exit
    out["stop_band"] = z_stop
    return out


def generate_signals(df_a, df_b, zwin, z_entry, z_exit, max_hold, z_stop):
    idx, ratio, roll_mean, roll_std, z = _common_ratio_z(df_a, df_b, zwin)
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position_state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(1, n):
        curr_z = z_vals[i]
        prev_z = z_vals[i - 1]

        if np.isnan(curr_z) or np.isnan(prev_z):
            continue

        if position_state == 0:
            # Entrada en largo: cruce hacia abajo de -z_entry (spread barato)
            if prev_z >= -z_entry and curr_z < -z_entry:
                entries_long.iloc[i] = True
                position_state = 1
                bars_held = 0
            # Entrada en corto: cruce hacia arriba de +z_entry (spread caro)
            elif prev_z <= z_entry and curr_z > z_entry:
                entries_short.iloc[i] = True
                position_state = -1
                bars_held = 0
        else:
            bars_held += 1
            if position_state == 1:
                hit_exit = curr_z >= -z_exit
                hit_stop = curr_z < -z_stop
                hit_time = bars_held >= max_hold
                if hit_exit or hit_stop or hit_time:
                    exits_long.iloc[i] = True
                    position_state = 0
                    bars_held = 0
            elif position_state == -1:
                hit_exit = curr_z <= z_exit
                hit_stop = curr_z > z_stop
                hit_time = bars_held >= max_hold
                if hit_exit or hit_stop or hit_time:
                    exits_short.iloc[i] = True
                    position_state = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short