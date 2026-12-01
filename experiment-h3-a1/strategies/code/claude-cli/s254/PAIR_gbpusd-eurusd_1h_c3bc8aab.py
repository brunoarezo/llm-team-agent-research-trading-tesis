import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_beta": (20, 200, "int"),
    "z_win": (10, 150, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.05, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, n_beta, z_win, z_entry, z_exit, hold_max):
    # df_a = gbpusd, df_b = eurusd (orden fijado por el enunciado del residuo)
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retornos log para estimar beta por regresion rodante (evita usar niveles I(1))
    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cov_ab = ret_a.rolling(n_beta, min_periods=n_beta).cov(ret_b)
    var_b = ret_b.rolling(n_beta, min_periods=n_beta).var()
    beta = cov_ab / var_b

    # Residuo del par sobre niveles, con beta conocida solo hasta la barra actual
    resid = log_a - beta * log_b

    mean_resid = resid.rolling(z_win, min_periods=z_win).mean()
    std_resid = resid.rolling(z_win, min_periods=z_win).std()
    z = (resid - mean_resid) / std_resid

    # Filtro de volatilidad del residuo: exige que la dispersion actual supere
    # su propia mediana historica reciente (500 barras hacia atras, sin fuga)
    median_std_500 = std_resid.rolling(500, min_periods=50).median()
    std_ok = (std_resid > median_std_500).astype(float)

    out = pd.DataFrame(
        {
            "beta": beta,
            "resid": resid,
            "mean_resid": mean_resid,
            "std_resid": std_resid,
            "z": z,
            "median_std_500": median_std_500,
            "std_ok": std_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_beta, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_beta, z_win, z_entry, z_exit, hold_max)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    ok_vals = ind["std_ok"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (compra gbpusd/vende eurusd), -1 = corto spread
    bars_in_trade = 0

    for i in range(len(idx)):
        z_t = z_vals[i]
        ok_t = ok_vals[i]

        if np.isnan(z_t) or np.isnan(ok_t):
            continue

        if position == 0:
            if z_t < -z_entry and ok_t == 1.0:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z_t > z_entry and ok_t == 1.0:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            reverted = abs(z_t) < z_exit
            timed_out = bars_in_trade >= hold_max
            blown_out = abs(z_t) > 2.0 * z_entry

            if reverted or timed_out or blown_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short