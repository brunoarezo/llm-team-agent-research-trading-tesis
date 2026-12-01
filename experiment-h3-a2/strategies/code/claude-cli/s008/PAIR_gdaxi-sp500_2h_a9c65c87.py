import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "window": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (10, 60, "int"),
}


def _session_overlap_mask(index):
    # Aproximación del solape de sesión tarde-europea / apertura EE.UU.:
    # bloque horario en el que Xetra sigue abierto y NYSE ya ha abierto.
    hours = index.hour
    return (hours >= 13) & (hours < 16)


def indicators(df_a, df_b, window, entry_z, exit_z, max_hold):
    # df_a = gdaxi, df_b = sp500 (orden dado en "Instrumentos: gdaxi, sp500")
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    overlap_mask = pd.Series(_session_overlap_mask(common_idx), index=common_idx)
    idx_overlap = common_idx[overlap_mask]

    ca = close_a.loc[idx_overlap]
    cb = close_b.loc[idx_overlap]

    ret_a = np.log(ca / ca.shift(1))
    ret_b = np.log(cb / cb.shift(1))

    cumret_a = ret_a.rolling(window, min_periods=window).sum()
    cumret_b = ret_b.rolling(window, min_periods=window).sum()

    spread = cumret_a - cumret_b
    spread_mean = spread.rolling(window, min_periods=window).mean()
    spread_std = spread.rolling(window, min_periods=window).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=common_idx)
    out["cumret_gdaxi"] = cumret_a.reindex(common_idx)
    out["cumret_sp500"] = cumret_b.reindex(common_idx)
    out["spread"] = spread.reindex(common_idx)
    out["spread_mean"] = spread_mean.reindex(common_idx)
    out["spread_std"] = spread_std.reindex(common_idx)
    out["zscore"] = zscore.reindex(common_idx)
    out["session_overlap"] = overlap_mask.reindex(common_idx).fillna(False)

    return out


def generate_signals(df_a, df_b, window, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, window, entry_z, exit_z, max_hold)

    z = ind["zscore"]
    mask = ind["session_overlap"].astype(bool)

    full_idx = df_a.index
    entries_long = pd.Series(False, index=full_idx)
    exits_long = pd.Series(False, index=full_idx)
    entries_short = pd.Series(False, index=full_idx)
    exits_short = pd.Series(False, index=full_idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for ts in ind.index:
        if not mask.loc[ts]:
            continue
        zv = z.loc[ts]
        if pd.isna(zv):
            continue

        if position == 0:
            if zv < -entry_z:
                entries_long.loc[ts] = True
                position = 1
                bars_held = 0
            elif zv > entry_z:
                entries_short.loc[ts] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zv) < exit_z or bars_held >= max_hold:
                exits_long.loc[ts] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zv) < exit_z or bars_held >= max_hold:
                exits_short.loc[ts] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short