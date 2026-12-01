import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_max": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(window=z_win, min_periods=z_win).mean()
    std = log_spread.rolling(window=z_win, min_periods=z_win).std()

    zscore = (log_spread - mean) / std.replace(0.0, np.nan)

    # Volatilidad realizada del spread en la ventana reciente
    spread_diff = log_spread.diff()
    realized_vol = spread_diff.rolling(window=z_win, min_periods=z_win).std()

    # Mediana de largo plazo de esa volatilidad, calculada solo con datos pasados
    long_term_vol_median = realized_vol.expanding(min_periods=z_win).median()

    vol_ratio = realized_vol / long_term_vol_median.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "realized_vol": realized_vol,
            "long_term_vol_median": long_term_vol_median,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_max)
    z = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    # 0 = plano, 1 = largo spread, -1 = corto spread
    state = 0
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        vr = vol_vals[i]

        valid = not (np.isnan(zv) or np.isnan(vr))

        if state == 0:
            if valid and vr <= vol_max:
                if zv <= -z_entry:
                    entradas_largo.iloc[i] = True
                    state = 1
                    bars_in_pos = 0
                elif zv >= z_entry:
                    entradas_corto.iloc[i] = True
                    state = -1
                    bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            exit_by_reversion = valid and (zv >= -z_exit)
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_reversion or exit_by_time:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            exit_by_reversion = valid and (zv <= z_exit)
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_reversion or exit_by_time:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto