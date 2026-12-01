import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "n_vol": (10, 100, "int"),
    "vol_max": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, n_z, umbral_z, umbral_salida, n_vol, vol_max):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean_n = spread.rolling(window=n_z, min_periods=n_z).mean()
    std_n = spread.rolling(window=n_z, min_periods=n_z).std()
    z = (spread - mean_n) / std_n

    spread_ret = spread.diff()
    vol_recent = spread_ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_hist_median = vol_recent.expanding(min_periods=n_vol).median()
    vol_ratio = vol_recent / vol_hist_median

    out = pd.DataFrame(index=common_index)
    out["spread"] = spread
    out["mean_n"] = mean_n
    out["std_n"] = std_n
    out["z"] = z
    out["vol_recent"] = vol_recent
    out["vol_hist_median"] = vol_hist_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_salida, n_vol, vol_max):
    ind = indicators(df_a, df_b, n_z, umbral_z, umbral_salida, n_vol, vol_max)

    # Todo el estado usado para decidir en la barra t proviene de t-1 (shift(1)),
    # nunca de información de la barra actual o futura.
    z = ind["z"].shift(1)
    vol_ratio = ind["vol_ratio"].shift(1)

    vol_ok = vol_ratio <= vol_max

    umbral_ruptura = 3.5

    cond_long_entry = (z < -umbral_z) & (z > -umbral_ruptura) & vol_ok
    cond_short_entry = (z > umbral_z) & (z < umbral_ruptura) & vol_ok
    cond_exit = (z.abs() < umbral_salida) | (z.abs() >= umbral_ruptura)

    entradas_largo = cond_long_entry.fillna(False)
    entradas_corto = cond_short_entry.fillna(False)

    cierre = (cond_exit & ~cond_long_entry & ~cond_short_entry).fillna(False)
    salidas_largo = cierre
    salidas_corto = cierre

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto