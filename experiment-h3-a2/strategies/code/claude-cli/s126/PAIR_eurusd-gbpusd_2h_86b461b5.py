import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_beta": (20, 120, "int"),
    "z_window": (20, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _prep(df_a, df_b, lookback_beta, z_window):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    log_a = np.log(df_a["close"].reindex(idx))
    log_b = np.log(df_b["close"].reindex(idx))

    # Beta estimada con datos hasta t-1 (se excluye la barra actual para evitar
    # que la propia observacion que se va a evaluar contamine su regresor).
    log_a_lag = log_a.shift(1)
    log_b_lag = log_b.shift(1)

    rolling_cov = log_a_lag.rolling(lookback_beta).cov(log_b_lag)
    rolling_var = log_b_lag.rolling(lookback_beta).var()
    beta = rolling_cov / rolling_var
    beta = beta.replace([np.inf, -np.inf], np.nan)

    spread = log_a - beta * log_b

    mean_spread = spread.rolling(z_window).mean()
    std_spread = spread.rolling(z_window).std()
    zscore = (spread - mean_spread) / std_spread
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    abs_dev = (spread - mean_spread).abs()
    rolling_max_dev = abs_dev.rolling(z_window).max()
    not_extreme = abs_dev < rolling_max_dev

    return idx, beta, spread, mean_spread, std_spread, zscore, abs_dev, rolling_max_dev, not_extreme


def indicators(df_a, df_b, lookback_beta, z_window, z_entry, z_exit, hold_max):
    (idx, beta, spread, mean_spread, std_spread, zscore,
     abs_dev, rolling_max_dev, not_extreme) = _prep(df_a, df_b, lookback_beta, z_window)

    out = pd.DataFrame(index=idx)
    out["beta"] = beta
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    out["abs_dev"] = abs_dev
    out["rolling_max_dev"] = rolling_max_dev
    out["not_extreme"] = not_extreme.astype(float)
    return out


def generate_signals(df_a, df_b, lookback_beta, z_window, z_entry, z_exit, hold_max):
    (idx, beta, spread, mean_spread, std_spread, zscore,
     abs_dev, rolling_max_dev, not_extreme) = _prep(df_a, df_b, lookback_beta, z_window)

    n = len(idx)
    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    z_vals = zscore.to_numpy()
    ok_vals = not_extreme.to_numpy()
    hold_max_i = int(hold_max)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    bars_held = 0

    for i in range(n):
        z = z_vals[i]
        ok = ok_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if ok and z < -z_entry:
                position = 1
                bars_held = 0
                long_entry[i] = True
            elif ok and z > z_entry:
                position = -1
                bars_held = 0
                short_entry[i] = True
        elif position == 1:
            bars_held += 1
            if abs(z) < z_exit or bars_held >= hold_max_i:
                long_exit[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(z) < z_exit or bars_held >= hold_max_i:
                short_exit[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto