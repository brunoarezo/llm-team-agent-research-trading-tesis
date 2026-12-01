import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_window": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana, z_window):
    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()

    cum_ret_a = log_ret_a.rolling(ventana).sum()
    cum_ret_b = log_ret_b.rolling(ventana).sum()

    std_a = log_ret_a.rolling(ventana).std()
    std_b = log_ret_b.rolling(ventana).std()

    norm_a = cum_ret_a / std_a
    norm_b = cum_ret_b / std_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(z_window).mean()
    spread_std = spread.rolling(z_window).std()

    zscore = (spread - spread_mean) / spread_std

    return spread, spread_mean, spread_std, zscore


def indicators(df_a, df_b, ventana, z_window, umbral_z, umbral_salida, hold_max):
    spread, spread_mean, spread_std, zscore = _spread_zscore(df_a, df_b, ventana, z_window)

    is_first_bar_of_session = df_a.index.normalize() != df_a.index.to_series().shift(1).dt.normalize()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["is_first_bar_of_session"] = is_first_bar_of_session.values
    return out


def generate_signals(df_a, df_b, ventana, z_window, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_window, umbral_z, umbral_salida, hold_max)
    zscore = ind["zscore"]
    valid_bar = ~ind["is_first_bar_of_session"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.values
    valid_vals = valid_bar.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            bars_in_trade = bars_in_trade + 1 if position != 0 else 0
            continue

        if position == 0:
            if valid_vals[i]:
                if z < -umbral_z:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif z > umbral_z:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if z >= -umbral_salida or bars_in_trade >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if z <= umbral_salida or bars_in_trade >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto