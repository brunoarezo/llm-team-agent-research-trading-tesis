import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    # df_a = audusd, df_b = usdcad
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std()
    mean_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(window=ventana, min_periods=ventana).std()

    z_a = (log_a - mean_a) / std_a.replace(0, np.nan)
    z_b = (log_b - mean_b) / std_b.replace(0, np.nan)

    spread = z_a + z_b

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["entry_upper"] = entry_z
    out["entry_lower"] = -entry_z
    out["exit_level"] = exit_z
    out["stop_upper"] = stop_z
    out["stop_lower"] = -stop_z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    spread = ind["spread"]
    n = len(spread)

    entradas_largo = pd.Series(False, index=spread.index)
    salidas_largo = pd.Series(False, index=spread.index)
    entradas_corto = pd.Series(False, index=spread.index)
    salidas_corto = pd.Series(False, index=spread.index)

    valid = spread.notna()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    spread_vals = spread.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        s = spread_vals[i]

        if position == 0:
            if s < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif s > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (s >= -exit_z) or (s < -stop_z) or (bars_in_pos >= hold_max):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (s <= exit_z) or (s > stop_z) or (bars_in_pos >= hold_max):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto