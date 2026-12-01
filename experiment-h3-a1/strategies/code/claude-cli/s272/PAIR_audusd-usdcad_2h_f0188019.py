import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_largo": (20, 200, "int"),      # ventana de la media/desv. del ratio (ancla larga no adaptativa)
    "z_in": (1.0, 3.0, "float"),      # umbral de entrada del z-score del spread
    "z_out": (0.1, 1.5, "float"),     # umbral de reversión para salir
    "hold_max": (5, 120, "int"),      # barras máximas en posición
    "vol_k": (1.0, 4.0, "float"),     # múltiplo de la mediana de vol. realizada permitido para operar
}


def _build_core(df_a, df_b, n_largo, z_in, z_out, hold_max, vol_k):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    inv_b = 1.0 / close_b
    ratio = close_a / inv_b

    sma = ratio.rolling(n_largo, min_periods=n_largo).mean()
    std = ratio.rolling(n_largo, min_periods=n_largo).std()
    z = (ratio - sma) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    vol_n = 20
    realized_vol = z.diff().rolling(vol_n, min_periods=vol_n).std()
    vol_median = realized_vol.rolling(250, min_periods=50).median()
    vol_ratio = realized_vol / vol_median
    quality_ok = vol_ratio <= vol_k

    stop_level = z_in + 1.5

    core = pd.DataFrame(
        {
            "ratio": ratio,
            "sma": sma,
            "std": std,
            "z": z,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
            "quality_ok": quality_ok.astype(bool),
        },
        index=idx,
    )
    core["stop_level"] = stop_level
    return core


def indicators(df_a, df_b, n_largo, z_in, z_out, hold_max, vol_k):
    core = _build_core(df_a, df_b, n_largo, z_in, z_out, hold_max, vol_k)
    return core


def generate_signals(df_a, df_b, n_largo, z_in, z_out, hold_max, vol_k):
    core = _build_core(df_a, df_b, n_largo, z_in, z_out, hold_max, vol_k)
    idx = core.index

    z = core["z"].to_numpy()
    quality_ok = core["quality_ok"].to_numpy()
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    stop_widen = z_in + 1.5

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        valid = quality_ok[i] and not math.isnan(zi)

        if position == 0:
            if valid:
                if zi < -z_in:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_in:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if not valid:
                if bars_in_pos >= hold_max:
                    exits_long[i] = True
                    position = 0
                    bars_in_pos = 0
                continue
            if abs(zi) < z_out or bars_in_pos >= hold_max or zi < -stop_widen:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if not valid:
                if bars_in_pos >= hold_max:
                    exits_short[i] = True
                    position = 0
                    bars_in_pos = 0
                continue
            if abs(zi) < z_out or bars_in_pos >= hold_max or zi > stop_widen:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx).reindex(df_a.index, fill_value=False)
    exits_long = pd.Series(exits_long, index=idx).reindex(df_a.index, fill_value=False)
    entries_short = pd.Series(entries_short, index=idx).reindex(df_a.index, fill_value=False)
    exits_short = pd.Series(exits_short, index=idx).reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short