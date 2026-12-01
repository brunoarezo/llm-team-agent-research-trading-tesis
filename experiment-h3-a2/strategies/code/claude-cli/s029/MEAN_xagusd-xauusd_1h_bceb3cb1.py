import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    # df_a = xagusd, df_b = xauusd (orden declarado en Instrumentos)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b  # s_t = log(xagusd) - log(xauusd)

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    spread_std_safe = spread_std.where(spread_std > 0)

    zscore = (spread - spread_mean) / spread_std_safe

    vol_a_median = df_a["volume"].rolling(window=20, min_periods=20).median()
    vol_b_median = df_b["volume"].rolling(window=20, min_periods=20).median()
    active = ((df_a["volume"] > vol_a_median) & (df_b["volume"] > vol_b_median)).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_a_median": vol_a_median,
            "vol_b_median": vol_b_median,
            "active": active,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold)

    n = len(df_a)
    z = ind["zscore"].to_numpy(copy=True)
    active = ind["active"].to_numpy(copy=True) > 0.5
    valid = ~np.isnan(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z[i]

        if position == 0:
            if active[i] and zi < -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif active[i] and zi > entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= max_hold:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= max_hold:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    entradas_largo = pd.Series(entries_long, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(exits_long, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entries_short, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(exits_short, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto