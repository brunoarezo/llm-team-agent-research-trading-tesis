import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (10, 80, "int"),
    "vol_n": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_and_stats(df_a, df_b, z_n, vol_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Normalización de cada log-precio (z-score propio) sobre z_n barras
    # para que ambas patas contribuyan en escala comparable al spread.
    mean_a = log_a.rolling(window=z_n, min_periods=z_n).mean()
    std_a = log_a.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    mean_b = log_b.rolling(window=z_n, min_periods=z_n).mean()
    std_b = log_b.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    norm_a = (log_a - mean_a) / std_a.replace(0, np.nan)
    norm_b = (log_b - mean_b) / std_b.replace(0, np.nan)

    spread = norm_a - norm_b

    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    zscore = (spread - spread_mean) / spread_std.replace(0, np.nan)

    # Volatilidad realizada conjunta: suma de retornos al cuadrado de ambas
    # divisas sobre vol_n barras (proxy de actividad conjunta del bloque).
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    realized_vol = (ret_a.pow(2) + ret_b.pow(2)).rolling(
        window=vol_n, min_periods=vol_n
    ).sum().pow(0.5)

    # Mediana histórica de esa volatilidad sobre una ventana más larga
    # (vol_n*4) para definir "compresión" relativa, sin mirar al futuro.
    vol_median = realized_vol.rolling(
        window=vol_n * 4, min_periods=vol_n * 4
    ).median()

    return spread, zscore, realized_vol, vol_median


def indicators(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max):
    spread, zscore, realized_vol, vol_median = _spread_and_stats(
        df_a, df_b, z_n, vol_n
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["compression"] = (realized_vol < vol_median).astype(float)
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max):
    spread, zscore, realized_vol, vol_median = _spread_and_stats(
        df_a, df_b, z_n, vol_n
    )

    valid = zscore.notna() & realized_vol.notna() & vol_median.notna()
    compressed = (realized_vol < vol_median) & valid

    raw_long_entry = (zscore < -z_entry) & compressed
    raw_short_entry = (zscore > z_entry) & compressed
    exit_condition = (zscore.abs() < z_exit) & valid

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_condition.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 0:
            # Prioridad al largo si ambas condiciones coincidieran (no debería
            # ocurrir por ser umbrales simétricos y excluyentes, pero se
            # garantiza exclusividad explícitamente).
            if raw_long_arr[i] and not raw_short_arr[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_arr[i] and not raw_long_arr[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short