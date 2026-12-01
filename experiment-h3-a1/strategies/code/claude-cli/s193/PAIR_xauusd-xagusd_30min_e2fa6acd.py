import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_min": (0.3, 3.0, "float"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media_spread = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv_spread = spread.rolling(window=n_z, min_periods=n_z).std(ddof=0)
    zscore = (spread - media_spread) / desv_spread.replace(0.0, np.nan)

    median_desv_200 = desv_spread.rolling(window=200, min_periods=20).median()
    vol_ratio = desv_spread / median_desv_200.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media_spread,
            "desv_spread": desv_spread,
            "zscore": zscore,
            "median_desv_200": median_desv_200,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min)
    idx = ind.index

    z_vals = ind["zscore"].values
    vr_vals = ind["vol_ratio"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        vrt = vr_vals[i]
        valid = not (np.isnan(zt) or np.isnan(vrt))

        if position == 0:
            if valid and vrt > vol_min:
                if zt < -z_in:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zt > z_in:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = False

            if valid and abs(zt) < z_out:
                exit_signal = True
            if bars_in_pos >= hold_max:
                exit_signal = True

            if exit_signal:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto