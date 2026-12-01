import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (15, 150, "int"),
    "entry_z": (1.5, 4.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (20, 400, "int"),
    "vol_filter_window": (250, 750, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_filter_window):
    # df_a = audusd, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Residuo log con beta fijo = 1 (sin estimar, sin grados de libertad)
    ratio = log_a - log_b

    ratio_mean = ratio.rolling(ventana, min_periods=ventana).mean()
    ratio_std = ratio.rolling(ventana, min_periods=ventana).std()

    z = (ratio - ratio_mean) / ratio_std

    # Filtro de volatilidad: solo operar cuando la desv.std actual del
    # residuo supera su propia mediana reciente (evita residuos comprimidos)
    std_median = ratio_std.rolling(vol_filter_window, min_periods=vol_filter_window).median()
    vol_ok = (ratio_std > std_median).astype(float)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "ratio_mean": ratio_mean,
            "ratio_std": ratio_std,
            "z": z,
            "std_median": std_median,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_filter_window):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_filter_window)

    z_vals = ind["z"].values
    vol_vals = ind["vol_ok"].values
    idx = ind.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (largo audusd/corto eurusd), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vol_ok_i = vol_vals[i] > 0.5
        valid = not np.isnan(zi) and vol_ok_i

        if position == 0:
            if valid and zi <= -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and zi >= entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            revert = (not np.isnan(zi)) and (abs(zi) <= exit_z)
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (revert or timed_out):
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (revert or timed_out):
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )