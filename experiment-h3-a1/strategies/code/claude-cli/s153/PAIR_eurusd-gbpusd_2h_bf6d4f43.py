import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    # Log-cociente entre eurusd (A) y gbpusd (B): equivale al eurgbp implícito.
    log_ratio = np.log(df_a["close"] / df_b["close"])

    # Media y desviación móviles calculadas exclusivamente con barras cerradas
    # (rolling no centrado: en la posición t solo entran t-lookback+1 ... t).
    rolling_mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    rolling_std = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    # Evita división por cero cuando la desviación es nula o no está definida.
    safe_std = rolling_std.replace(0.0, np.nan)
    zscore = (log_ratio - rolling_mean) / safe_std

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    n = len(z)

    long_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    z_values = z.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_values[i]

        if np.isnan(zi):
            # Sin z-score válido (arranque de la ventana): no se decide nada.
            continue

        if position == 0:
            # Solo se evalúan entradas cuando no hay posición abierta,
            # así una misma barra nunca produce entrada y salida a la vez.
            if zi <= -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi >= z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            # Con posición abierta solo se evalúan salidas.
            bars_in_position += 1
            reverted = abs(zi) <= z_exit
            timed_out = bars_in_position >= hold_max

            if reverted or timed_out:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_position = 0

    return long_entries, long_exits, short_entries, short_exits