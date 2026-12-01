import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 150, "int"),        # ventana para media/desv. del spread
    "entry_z": (1.0, 3.5, "float"),      # umbral de z-score para abrir posición
    "exit_z": (0.0, 1.5, "float"),       # umbral de z-score para cerrar posición
    "std_ratio_min": (0.3, 1.5, "float"),# desv. mínima relativa a su mediana de 500 barras
    "max_bars": (10, 300, "int"),        # barras máximas en posición antes de salida forzada
}

_STD_REF_WINDOW = 500  # ventana fija de referencia para medir actividad del spread


def indicators(df_a, df_b, lookback, entry_z, exit_z, std_ratio_min, max_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    zscore = (spread - spread_mean) / spread_std

    ref_min_periods = max(lookback, _STD_REF_WINDOW // 5)
    std_median_ref = spread_std.rolling(
        window=_STD_REF_WINDOW, min_periods=ref_min_periods
    ).median()
    std_ratio = spread_std / std_median_ref

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "std_median_ref": std_median_ref,
            "std_ratio": std_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, std_ratio_min, max_bars):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, std_ratio_min, max_bars)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"].to_numpy()
    ratio = ind["std_ratio"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zt = z[i]
        rt = ratio[i]
        if np.isnan(zt) or np.isnan(rt):
            continue

        if position == 0:
            if zt <= -entry_z and rt >= std_ratio_min:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zt >= entry_z and rt >= std_ratio_min:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zt >= -exit_z or bars_in_pos >= max_bars:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zt <= exit_z or bars_in_pos >= max_bars:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short