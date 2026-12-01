import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_and_zscore(df_a, df_b, z_n):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) + np.log(close_b)
    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    return out.reindex(df_a.index)


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max):
    return _spread_and_zscore(df_a, df_b, z_n)


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max):
    ind = _spread_and_zscore(df_a, df_b, z_n)
    z = ind["zscore"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(len(idx)):
        zi = z.iloc[i]

        if pd.isna(zi):
            continue

        if position == 0:
            if zi <= -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi >= z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if zi >= -z_out or bars_in_trade >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if zi <= z_out or bars_in_trade >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto