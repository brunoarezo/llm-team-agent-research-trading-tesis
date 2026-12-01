import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (10, 80, "int"),
    "reg_n": (50, 300, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _build(df_a, df_b, z_n, reg_n):
    close_a = df_a["close"]
    close_b = df_b["close"]
    spread = np.log(close_a) - np.log(close_b)

    mean_s = spread.rolling(z_n, min_periods=z_n).mean()
    std_s = spread.rolling(z_n, min_periods=z_n).std()
    z = (spread - mean_s) / std_s

    # Régimen: mediana histórica (causal, expanding) de std_s sobre reg_n barras
    std_median = std_s.rolling(reg_n, min_periods=reg_n).median()
    regime_ok = std_s < std_median

    return spread, mean_s, std_s, z, std_median, regime_ok


def indicators(df_a, df_b, z_n, reg_n, z_entry, z_exit, hold_max):
    spread, mean_s, std_s, z, std_median, regime_ok = _build(df_a, df_b, z_n, reg_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["std_median"] = std_median
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df_a, df_b, z_n, reg_n, z_entry, z_exit, hold_max):
    spread, mean_s, std_s, z, std_median, regime_ok = _build(df_a, df_b, z_n, reg_n)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & regime_ok.notna()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    regime_vals = regime_ok.fillna(False).values

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if regime_vals[i]:
                if zi < -z_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < z_exit or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < z_exit or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short