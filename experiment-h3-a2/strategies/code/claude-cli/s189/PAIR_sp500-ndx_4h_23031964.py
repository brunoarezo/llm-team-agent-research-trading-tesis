import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 0.75, "float"),
    "act_mult": (0.8, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _prep(df_a, df_b, ventana):
    """Alinea las dos series por índice y calcula spread, z-score y actividad."""
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    spread = np.log(a["close"]) - np.log(b["close"])
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    activity = a["volume"].fillna(0.0) + b["volume"].fillna(0.0)
    activity_mean = activity.rolling(window=ventana, min_periods=ventana).mean()

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "activity": activity,
            "activity_mean": activity_mean,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max):
    return _prep(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, act_mult, hold_max):
    ind = _prep(df_a, df_b, ventana)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["zscore"].to_numpy()
    act = ind["activity"].to_numpy()
    act_mean = ind["activity_mean"].to_numpy()

    valid = (
        ~np.isnan(z)
        & ~np.isnan(act_mean)
    )

    position = 0  # 0 flat, 1 largo del spread, -1 corto del spread
    bars_held = 0

    for i in range(len(idx)):
        if not valid[i]:
            continue

        zi = z[i]
        act_ok = act[i] > act_mult * act_mean[i]

        if position == 0:
            long_cond = act_ok and (zi < -entry_z)
            short_cond = act_ok and (zi > entry_z)
            if long_cond and not short_cond:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif short_cond and not long_cond:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto