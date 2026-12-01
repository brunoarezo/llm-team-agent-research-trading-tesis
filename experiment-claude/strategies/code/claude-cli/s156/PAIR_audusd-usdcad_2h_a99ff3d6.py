import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 100, "int"),
    "drift_max": (1.0, 5.0, "float"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, drift_max):
    # df_a = audusd, df_b = usdcad
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # spread = log(audusd) - log(1/usdcad) = log(audusd) + log(usdcad)
    spread = log_a + log_b

    spread_mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(window=z_n, min_periods=z_n).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)

    zscore = (spread - spread_mean) / spread_std_safe

    # Filtro de estacionariedad: deriva de la media larga del spread
    long_n = 3 * z_n
    long_mean = spread.rolling(window=long_n, min_periods=long_n).mean()
    long_std = spread.rolling(window=long_n, min_periods=long_n).std()
    long_std_safe = long_std.replace(0.0, np.nan)

    # solo usa historia pasada: shift positivo (hacia atrás), no hay lookahead
    long_mean_lag = long_mean.shift(long_n)

    drift = (long_mean - long_mean_lag) / long_std_safe
    drift_ok = drift.abs() <= drift_max
    drift_ok = drift_ok.fillna(False)

    out = pd.DataFrame(
        {
            "log_audusd": log_a,
            "log_usdcad": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "long_mean": long_mean,
            "long_mean_lag": long_mean_lag,
            "drift": drift,
            "drift_ok": drift_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, hold_max, drift_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max, drift_max)

    z = ind["zscore"].to_numpy()
    ok = ind["drift_ok"].to_numpy()
    n = len(ind)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        zi_valid = not np.isnan(zi)

        if position == 0:
            if zi_valid and ok[i]:
                if zi < -z_entry:
                    entries_long[i] = True
                    position = 1
                    bars_held = 0
                elif zi > z_entry:
                    entries_short[i] = True
                    position = -1
                    bars_held = 0
        else:
            bars_held += 1
            exit_cond = bars_held >= hold_max
            if zi_valid and abs(zi) < z_exit:
                exit_cond = True

            if exit_cond:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_held = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )