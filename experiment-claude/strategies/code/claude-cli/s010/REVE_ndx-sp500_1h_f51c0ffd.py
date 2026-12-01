import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_bars": (4, 48, "int"),
}


def indicators(df_a, df_b, z_len, entry_z, exit_z, max_bars):
    idx = df_a.index
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    spread_mean = spread.rolling(z_len).mean()
    spread_std = spread.rolling(z_len).std()
    zscore = (spread - spread_mean) / spread_std

    hour = pd.Series(idx.hour, index=idx)
    in_cash_session = (hour >= 14) & (hour < 21)
    forced_close_bar = hour == 15  # primera barra cerrada tras las 15:00 UTC

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["hour"] = hour
    out["in_cash_session"] = in_cash_session
    out["forced_close_bar"] = forced_close_bar
    return out


def generate_signals(df_a, df_b, z_len, entry_z, exit_z, max_bars):
    ind = indicators(df_a, df_b, z_len, entry_z, exit_z, max_bars)

    zscore = ind["zscore"].to_numpy()
    outside_session = (~ind["in_cash_session"]).to_numpy()
    forced_close = ind["forced_close_bar"].to_numpy()

    n = len(zscore)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = zscore[i]
        if np.isnan(z):
            continue

        if position == 0:
            if outside_session[i]:
                if z > entry_z:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
                elif z < -entry_z:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(z) < exit_z) or forced_close[i] or (bars_in_pos >= max_bars)
            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=ind.index)
    exits_long = pd.Series(exits_long, index=ind.index)
    entries_short = pd.Series(entries_short, index=ind.index)
    exits_short = pd.Series(exits_short, index=ind.index)

    return entries_long, exits_long, entries_short, exits_short