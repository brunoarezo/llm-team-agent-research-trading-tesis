import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "disp_pct": (0.1, 0.9, "float"),
}

_DISP_LOOKBACK = 500  # ventana fija del percentil rodante de dispersión, no es libre


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, disp_pct):
    # df_a = audjpy, df_b = eurjpy (orden del par tal como se pasa al motor)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    std = spread.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    z = (spread - mean) / std
    z = z.where(std > 0)

    disp_min_periods = min(100, _DISP_LOOKBACK)
    disp_rank = std.rolling(
        window=_DISP_LOOKBACK, min_periods=disp_min_periods
    ).rank(pct=True)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": mean,
            "spread_std": std,
            "z": z,
            "disp_rank": disp_rank,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, disp_pct):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, disp_pct)
    z = ind["z"]
    disp_rank = ind["disp_rank"]

    valid = z.notna() & disp_rank.notna()

    long_entry_raw = (z <= -z_entry) & (disp_rank >= disp_pct) & valid
    short_entry_raw = (z >= z_entry) & (disp_rank >= disp_pct) & valid
    exit_raw = (z.abs() <= z_exit) & valid

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (audjpy vs eurjpy), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid.iat[i]:
            continue

        if position == 0:
            if long_entry_raw.iat[i]:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_raw.iat[i]:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = exit_raw.iat[i] or bars_in_pos >= hold_max
            if should_exit:
                if position == 1:
                    exits_long.iat[i] = True
                else:
                    exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short