import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    z_score = (log_ratio - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z_score"] = z_score

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, max_hold)
    z = ind["z_score"]

    n = len(z)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_position = 0
    neutral_since_last = True  # permite reentrar en la misma direccion

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            # Actualiza si ha pasado por zona neutra (para permitir reentradas)
            if abs(zi) <= z_exit:
                neutral_since_last = True

            if zi <= -z_entry and neutral_since_last:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
                neutral_since_last = False
            elif zi >= z_entry and neutral_since_last:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
                neutral_since_last = False
        else:
            bars_in_position += 1

            if position == 1:
                if abs(zi) <= z_exit or bars_in_position >= max_hold:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_position = 0
                    if abs(zi) <= z_exit:
                        neutral_since_last = True
            elif position == -1:
                if abs(zi) <= z_exit or bars_in_position >= max_hold:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_position = 0
                    if abs(zi) <= z_exit:
                        neutral_since_last = True

    return entries_long, exits_long, entries_short, exits_short