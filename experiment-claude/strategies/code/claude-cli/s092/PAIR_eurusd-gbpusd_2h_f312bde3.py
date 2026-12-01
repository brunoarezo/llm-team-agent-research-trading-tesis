import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "n_vol": (10, 100, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_lookback, entry_z, exit_z, n_vol, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(n_lookback).mean()
    std_a = log_a.rolling(n_lookback).std()
    mean_b = log_b.rolling(n_lookback).mean()
    std_b = log_b.rolling(n_lookback).std()

    rz_a = (log_a - mean_a) / std_a
    rz_b = (log_b - mean_b) / std_b

    spread_z = rz_a - rz_b
    spread_ret = spread_z.diff()

    realized_vol = spread_ret.rolling(n_vol).std()
    # percentil histórico causal: solo usa datos hasta la barra actual (expanding)
    vol_p40 = realized_vol.expanding(min_periods=n_vol).quantile(0.4)
    vol_filter = (realized_vol > vol_p40).astype(float)

    out = pd.DataFrame(
        {
            "rz_a": rz_a,
            "rz_b": rz_b,
            "spread_z": spread_z,
            "realized_vol": realized_vol,
            "vol_p40": vol_p40,
            "vol_filter": vol_filter,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_lookback, entry_z, exit_z, n_vol, hold_max):
    ind = indicators(df_a, df_b, n_lookback, entry_z, exit_z, n_vol, hold_max)
    spread_z = ind["spread_z"]
    vol_filter = ind["vol_filter"]

    idx = df_a.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        z = spread_z.iloc[i]
        vf = vol_filter.iloc[i]

        if pd.isna(z) or pd.isna(vf):
            continue

        if position == 0:
            if vf >= 0.5 and z < -entry_z:
                position = 1
                bars_held = 0
                long_entries.iloc[i] = True
            elif vf >= 0.5 and z > entry_z:
                position = -1
                bars_held = 0
                short_entries.iloc[i] = True
        else:
            bars_held += 1
            if position == 1:
                if abs(z) < exit_z or bars_held >= hold_max:
                    position = 0
                    long_exits.iloc[i] = True
            elif position == -1:
                if abs(z) < exit_z or bars_held >= hold_max:
                    position = 0
                    short_exits.iloc[i] = True

    return long_entries, long_exits, short_entries, short_exits