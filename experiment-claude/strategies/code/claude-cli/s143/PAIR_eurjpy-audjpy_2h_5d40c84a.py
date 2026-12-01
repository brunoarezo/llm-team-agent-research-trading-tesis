import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # log-spread eurjpy - audjpy sobre barras cerradas
    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    # filtro de calma: volatilidad realizada reciente del spread
    # frente a su mediana histórica (lookback/4 vs lookback)
    vol_window = max(2, ventana // 4)
    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(vol_window, min_periods=vol_window).std()
    vol_median = realized_vol.rolling(ventana, min_periods=ventana).median()
    calm = realized_vol < vol_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "calm": calm,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["zscore"]
    calm = ind["calm"]

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    bars_held = 0

    for t in idx:
        zt = z.loc[t]
        calmt = calm.loc[t]

        if pd.isna(zt) or pd.isna(calmt):
            continue

        if position == 0:
            # spread barato y calma -> largo el spread (compra A, vende B)
            if bool(calmt) and zt < -entry_z:
                position = 1
                bars_held = 0
                entradas_largo.loc[t] = True
            # spread caro y calma -> corto el spread (vende A, compra B)
            elif bool(calmt) and zt > entry_z:
                position = -1
                bars_held = 0
                entradas_corto.loc[t] = True

        elif position == 1:
            bars_held += 1
            if abs(zt) < exit_z or bars_held >= hold_max:
                salidas_largo.loc[t] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if abs(zt) < exit_z or bars_held >= hold_max:
                salidas_corto.loc[t] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto