import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (5, 30, "int"),
    "M": (100, 400, "int"),
    "k": (1.0, 3.0, "float"),
    "rejection_frac": (0.2, 0.6, "float"),
    "hold_max": (8, 30, "int"),
}


def indicators(df, N, M, k, rejection_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de N barras (usa solo close hasta la barra actual, ya cerrada)
    cum_ret_n = close / close.shift(N) - 1.0

    # Media y desviación típica del retorno acumulado sobre ventana larga M
    roll_mean = cum_ret_n.rolling(M).mean()
    roll_std = cum_ret_n.rolling(M).std()

    # z-score del retorno acumulado respecto a su propia distribución reciente
    z_score = (cum_ret_n - roll_mean) / roll_std.replace(0.0, np.nan)

    # Ratio de rechazo: dónde cerró la barra dentro de su propio rango [low, high]
    bar_range = (high - low).replace(0.0, np.nan)
    rejection_ratio = (close - low) / bar_range
    rejection_ratio = rejection_ratio.fillna(0.0)

    # Media móvil simple de N barras, usada como nivel de recuperación para salir
    sma_n = close.rolling(N).mean()

    entry_signal = (z_score < -k) & (rejection_ratio > rejection_frac)

    out = pd.DataFrame(
        {
            "cum_ret_n": cum_ret_n,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z_score": z_score,
            "rejection_ratio": rejection_ratio,
            "sma_n": sma_n,
            "close": close,
            "entry_signal": entry_signal.fillna(False),
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, M, k, rejection_frac, hold_max):
    ind = indicators(df, N, M, k, rejection_frac, hold_max)

    entry_raw = ind["entry_signal"].to_numpy()
    exit_price_cond = (ind["close"] >= ind["sma_n"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_price_cond[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits