import pandas as pd
import numpy as np

# Estrategia: reversion del spread ni225-gdaxi por z-score del log-cociente (4h)
# A = ni225, B = gdaxi. "Largo spread" = largo ni225 / corto gdaxi.
#                        "Corto spread" = corto ni225 / largo gdaxi.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),     # barras para la media/desv. movil del spread
    "entry_z": (1.0, 3.0, "float"),  # |z| a partir del cual se abre posicion
    "exit_z": (0.1, 1.0, "float"),   # |z| por debajo del cual se cierra por convergencia
    "stop_z": (2.5, 5.0, "float"),   # |z| por encima del cual se cierra por ruptura
    "hold_max": (20, 150, "int"),    # barras maximas en posicion sin convergencia
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Solo barras con dato en ambas series (sin mirar al futuro, solo sincronizacion)
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "close_a": close_a,
            "close_b": close_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["zscore"]

    idx = ind.index
    n = len(idx)

    long_entry = pd.Series(False, index=idx)
    long_exit = pd.Series(False, index=idx)
    short_entry = pd.Series(False, index=idx)
    short_exit = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                position = 1
                bars_in_pos = 0
                long_entry.iloc[i] = True
            elif zi > entry_z:
                position = -1
                bars_in_pos = 0
                short_entry.iloc[i] = True
        else:
            bars_in_pos += 1
            az = abs(zi)
            exit_now = (az < exit_z) or (az > stop_z) or (bars_in_pos >= hold_max)
            if exit_now:
                if position == 1:
                    long_exit.iloc[i] = True
                else:
                    short_exit.iloc[i] = True
                position = 0
                bars_in_pos = 0

    # Alinear con el indice original de A; barras sin par en B quedan sin senal
    long_entry = long_entry.reindex(df_a.index, fill_value=False)
    long_exit = long_exit.reindex(df_a.index, fill_value=False)
    short_entry = short_entry.reindex(df_a.index, fill_value=False)
    short_exit = short_exit.reindex(df_a.index, fill_value=False)

    return long_entry, long_exit, short_entry, short_exit