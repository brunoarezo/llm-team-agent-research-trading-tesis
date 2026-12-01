import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_win": (20, 200, "int"),
}


def _log_spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    # audusd invertido en signo respecto a usdcad para alinear la dirección USD:
    # s = log(audusd) - log(usdcad)  (equivalente a log(audusd) + (-log(usdcad)))
    s = log_a - log_b
    return s.reindex(df_a.index)


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_win):
    s = _log_spread(df_a, df_b)

    mean_s = s.rolling(window=z_win, min_periods=z_win).mean()
    std_s = s.rolling(window=z_win, min_periods=z_win).std()

    z = (s - mean_s) / std_s

    # amplitud de la dislocación: std actual vs su mediana histórica reciente
    std_median = std_s.rolling(window=vol_win, min_periods=vol_win).median()
    std_above_median = std_s > std_median

    out = pd.DataFrame(
        {
            "spread": s,
            "mean_spread": mean_s,
            "std_spread": std_s,
            "zscore": z,
            "std_median": std_median,
            "std_above_median": std_above_median,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_win):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_win)
    z = ind["zscore"]
    amplio = ind["std_above_median"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & amplio.notna()

    # Condiciones crudas de entrada (spread barato -> largo; spread caro -> corto)
    raw_long_entry = valid & (z < -z_entry) & amplio
    raw_short_entry = valid & (z > z_entry) & amplio

    # Condiciones crudas de salida (cruce hacia la media)
    raw_long_exit = valid & (z > -z_exit)
    raw_short_exit = valid & (z < z_exit)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    rl_entry = raw_long_entry.values
    rs_entry = raw_short_entry.values
    rl_exit = raw_long_exit.values
    rs_exit = raw_short_exit.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if rl_exit[i] or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if rs_exit[i] or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if rl_entry[i] and not rs_entry[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif rs_entry[i] and not rl_entry[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto