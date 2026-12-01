import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_sd": (1.0, 3.5, "float"),
    "n_sma_larga": (50, 300, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_banda, k_sd, n_sma_larga, hold_max):
    close = df["close"]

    sma_banda = close.rolling(n_banda, min_periods=n_banda).mean()
    std_banda = close.rolling(n_banda, min_periods=n_banda).std()
    banda_inferior = sma_banda - k_sd * std_banda
    sma_larga = close.rolling(n_sma_larga, min_periods=n_sma_larga).mean()

    distancia_banda = close - banda_inferior
    distancia_tendencia = close - sma_larga

    out = pd.DataFrame(
        {
            "sma_banda": sma_banda,
            "std_banda": std_banda,
            "banda_inferior": banda_inferior,
            "sma_larga": sma_larga,
            "distancia_banda": distancia_banda,
            "distancia_tendencia": distancia_tendencia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_banda, k_sd, n_sma_larga, hold_max):
    ind = indicators(df, n_banda, k_sd, n_sma_larga, hold_max)
    close = df["close"]

    cond_banda = close < ind["banda_inferior"]
    cond_tendencia = close > ind["sma_larga"]
    raw_entry = (cond_banda & cond_tendencia).fillna(False)

    raw_exit_signal = (close > ind["sma_banda"]).fillna(False)

    valid = ~(ind["sma_banda"].isna() | ind["sma_larga"].isna())

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_signal.to_numpy()
    valid_vals = valid.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        if in_position:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s