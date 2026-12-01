import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.2, 1.2, "float"),
    "hold_max": (10, 60, "int"),
    "hour_start": (5, 9, "int"),
}

_HOUR_END = 20  # fin fijo de la ventana de solapamiento Londres-Nueva York (UTC)


def _compute(df_a, df_b, z_win, hour_start):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(a) - np.log(b)
    sma = spread.rolling(z_win, min_periods=z_win).mean()
    resid = spread - sma
    sigma = resid.rolling(z_win, min_periods=z_win).std()
    z = resid / sigma.replace(0.0, np.nan)

    hour = pd.Series(idx.hour, index=idx)
    in_window = (hour >= hour_start) & (hour < _HOUR_END)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["sma"] = sma
    out["resid"] = resid
    out["sigma"] = sigma
    out["z"] = z
    out["in_window"] = in_window
    return out


def indicators(df_a, df_b, z_win, entry_z, exit_z, hold_max, hour_start):
    return _compute(df_a, df_b, z_win, hour_start)


def generate_signals(df_a, df_b, z_win, entry_z, exit_z, hold_max, hour_start):
    data = _compute(df_a, df_b, z_win, hour_start)
    z = data["z"]
    in_window = data["in_window"]
    idx = data.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    win_vals = in_window.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        wi = win_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and wi:
                if zi < -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            force_close = (not wi) or (bars_in_pos >= hold_max)
            resolved = valid and (abs(zi) < exit_z)

            if position == 1 and (resolved or force_close):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (resolved or force_close):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short