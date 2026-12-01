import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_bars": (5, 80, "int"),
    "vol_pctl": (0.05, 0.6, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_bars, vol_pctl):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    # spread entre los log-precios (aisla el componente no-yen: aud vs gbp)
    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(n_z, min_periods=n_z).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # umbral de volatilidad mínima del residuo: percentil bajo histórico
    # de la propia desviación típica rodante, calculado de forma causal
    vol_window = max(n_z * 4, n_z + 1)
    vol_threshold = spread_std.rolling(vol_window, min_periods=vol_window).quantile(vol_pctl)
    vol_ok = spread_std > vol_threshold

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_threshold": vol_threshold,
            "vol_ok": vol_ok.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_bars, vol_pctl):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_bars, vol_pctl)
    idx = ind.index

    z = ind["zscore"]
    prev_z = z.shift(1)
    vol_ok = ind["vol_ok"]

    # cruce a la baja / al alza del umbral de entrada, ya completado en la barra actual
    long_cond = (z < -z_entrada) & (prev_z >= -z_entrada) & vol_ok & z.notna() & prev_z.notna()
    short_cond = (z > z_entrada) & (prev_z <= z_entrada) & vol_ok & z.notna() & prev_z.notna()

    z_vals = z.to_numpy()
    long_cond_vals = long_cond.to_numpy()
    short_cond_vals = short_cond.to_numpy()

    n = len(idx)
    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for t in range(n):
        zt = z_vals[t]

        if position == 0:
            if long_cond_vals[t]:
                position = 1
                bars_in_trade = 0
                long_entry[t] = True
            elif short_cond_vals[t]:
                position = -1
                bars_in_trade = 0
                short_entry[t] = True

        elif position == 1:
            bars_in_trade += 1
            reverted = (not np.isnan(zt)) and (-z_salida < zt < z_salida)
            timed_out = bars_in_trade >= hold_bars
            if reverted or timed_out:
                long_exit[t] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            reverted = (not np.isnan(zt)) and (-z_salida < zt < z_salida)
            timed_out = bars_in_trade >= hold_bars
            if reverted or timed_out:
                short_exit[t] = True
                position = 0
                bars_in_trade = 0

    long_entry_s = pd.Series(long_entry, index=idx).reindex(df_a.index, fill_value=False)
    long_exit_s = pd.Series(long_exit, index=idx).reindex(df_a.index, fill_value=False)
    short_entry_s = pd.Series(short_entry, index=idx).reindex(df_a.index, fill_value=False)
    short_exit_s = pd.Series(short_exit, index=idx).reindex(df_a.index, fill_value=False)

    return long_entry_s, long_exit_s, short_entry_s, short_exit_s