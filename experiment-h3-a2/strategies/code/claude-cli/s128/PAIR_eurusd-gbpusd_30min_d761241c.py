import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max):
    """
    Spread = log(close_a) - log(close_b), z-score sobre ventana de
    lookback_bars barras. El z-score usado para decidir (zscore_signal) se
    desplaza una barra hacia adelante para que la decisión de la barra t se
    apoye únicamente en información de la barra t-1 (ya cerrada).
    """
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=lookback_bars, min_periods=lookback_bars).mean()
    spread_std = spread.rolling(window=lookback_bars, min_periods=lookback_bars).std()

    zscore = (spread - spread_mean) / spread_std
    # Solo se puede actuar con el z-score de la barra previa ya cerrada.
    zscore_signal = zscore.shift(1)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "zscore_signal": zscore_signal,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max)
    z = ind["zscore_signal"]
    idx = ind.index
    n = len(idx)

    long_entry = pd.Series(False, index=idx)
    long_exit = pd.Series(False, index=idx)
    short_entry = pd.Series(False, index=idx)
    short_exit = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    exit_threshold = abs(exit_z)

    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            # Solo se evalúan entradas cuando no hay posición abierta.
            if valid and zi < -entry_z:
                long_entry.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif valid and zi > entry_z:
                short_entry.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            # Solo se evalúan salidas cuando hay posición abierta:
            # nunca puede coexistir una entrada y una salida en la misma barra.
            bars_in_position += 1
            should_exit = (valid and abs(zi) <= exit_threshold) or (bars_in_position >= hold_max)
            if should_exit:
                if position == 1:
                    long_exit.iloc[i] = True
                else:
                    short_exit.iloc[i] = True
                position = 0
                bars_in_position = 0

    # Realineación defensiva con el marco original de la pata A.
    long_entry = long_entry.reindex(df_a.index, fill_value=False)
    long_exit = long_exit.reindex(df_a.index, fill_value=False)
    short_entry = short_entry.reindex(df_a.index, fill_value=False)
    short_exit = short_exit.reindex(df_a.index, fill_value=False)

    return long_entry, long_exit, short_entry, short_exit