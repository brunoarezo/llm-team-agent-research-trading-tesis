import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "disp_lookback": (100, 400, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_lookback):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).rename("spread")

    mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    # Dispersión reciente comparada con su propia mediana histórica causal
    # (evita operar cuando la dispersión está comprimida y el residuo no
    # cubre el doble spread).
    disp_median = std.rolling(window=disp_lookback, min_periods=1).median()
    wide_dispersion = (std > disp_median).fillna(False)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "disp_median": disp_median,
            "wide_dispersion": wide_dispersion,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_lookback):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_lookback)

    idx = df_a.index
    n = len(idx)

    z_list = ind["z"].tolist()
    wide_list = ind["wide_dispersion"].tolist()

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_list[i]
        wi = bool(wide_list[i])
        zi_valid = zi is not None and not (isinstance(zi, float) and math.isnan(zi))

        if position == 0:
            if zi_valid and wi:
                if zi < -entry_z:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            mean_revert = zi_valid and abs(zi) < exit_z
            time_stop = bars_in_pos >= hold_max
            if mean_revert or time_stop:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx, dtype=bool)
    salidas_largo = pd.Series(exits_long, index=idx, dtype=bool)
    entradas_corto = pd.Series(entries_short, index=idx, dtype=bool)
    salidas_corto = pd.Series(exits_short, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto