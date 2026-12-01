import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zscore_window": (60, 750, "int"),
    "entry_z": (1.2, 3.5, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_chf = np.log(1.0 / df_b["close"])
    residual = (log_a - log_chf).reindex(df_a.index)
    return residual


def indicators(df_a, df_b, zscore_window, entry_z, exit_z, hold_max):
    residual = _compute_residual(df_a, df_b)

    media = residual.rolling(window=zscore_window, min_periods=zscore_window).mean()
    desv = residual.rolling(window=zscore_window, min_periods=zscore_window).std()

    zscore = (residual - media) / desv.replace(0.0, np.nan)

    desv_mediana = desv.rolling(window=500, min_periods=500).median()
    dispersion_ok = desv > desv_mediana

    out = pd.DataFrame(
        {
            "residual": residual,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "desv_mediana": desv_mediana,
            "dispersion_ok": dispersion_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, zscore_window, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, zscore_window, entry_z, exit_z, hold_max)
    zscore = ind["zscore"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    disp_vals = dispersion_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]
        disp = disp_vals[i]
        valid = not math.isnan(z)

        long_entry = False
        short_entry = False
        long_exit = False
        short_exit = False

        if position == 0:
            if valid and disp:
                if z <= -entry_z:
                    long_entry = True
                    position = 1
                    bars_in_pos = 0
                elif z >= entry_z:
                    short_entry = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (valid and abs(z) <= exit_z) or bars_in_pos >= hold_max:
                long_exit = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid and abs(z) <= exit_z) or bars_in_pos >= hold_max:
                short_exit = True
                position = 0
                bars_in_pos = 0

        entradas_largo.iloc[i] = long_entry
        salidas_largo.iloc[i] = long_exit
        entradas_corto.iloc[i] = short_entry
        salidas_corto.iloc[i] = short_exit

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto