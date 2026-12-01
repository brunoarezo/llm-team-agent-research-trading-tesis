import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_win": (20, 150, "int"),
    "hold_max": (5, 80, "int"),
}


def _spread_frame(df_a, df_b, z_win, vol_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    # dispersión reciente vs su propia mediana histórica (sin usar datos futuros)
    std_median = std.rolling(vol_win, min_periods=vol_win).median()
    vol_ok = std > std_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "zscore": z,
            "std_median": std_median,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def indicators(df_a, df_b, z_win, z_in, z_out, vol_win, hold_max):
    return _spread_frame(df_a, df_b, z_win, vol_win)


def generate_signals(df_a, df_b, z_win, z_in, z_out, vol_win, hold_max):
    ind = _spread_frame(df_a, df_b, z_win, vol_win)
    z = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna()

    raw_long_entry = valid & vol_ok & (z <= -z_in)
    raw_short_entry = valid & vol_ok & (z >= z_in)
    exit_zone = valid & (z.abs() <= z_out)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_zone.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_arr[i] and not raw_short_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif raw_short_arr[i] and not raw_long_arr[i]:
                position = -1
                bars_in_pos = 0
                ec[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                sl[i] = True
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                sc[i] = True

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto