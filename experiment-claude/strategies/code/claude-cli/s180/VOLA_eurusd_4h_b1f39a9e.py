import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.2, 3.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.2, 3.0, "float"),
}


def indicators(df, k_rango, n_atr, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Rango de cada barra cerrada.
    rng = high - low

    # Media del rango de las n_atr barras PREVIAS a la barra actual (excluye
    # la propia barra actual, por eso el shift(1) antes del rolling).
    avg_rng_prev = rng.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    # Ratio de expansión: cuánto más grande es el rango actual respecto a la
    # media reciente de rangos anteriores.
    rng_ratio = rng / avg_rng_prev.replace(0, np.nan)

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo,
    # 1 = máximo). Usa solo datos de la barra ya cerrada.
    safe_rng = rng.replace(0, np.nan)
    close_pos = (close - low) / safe_rng

    # Retorno intrabarra (apertura -> cierre) de la barra cerrada.
    bar_ret = close - open_

    # ATR simple (media del rango) sobre n_atr barras, incluyendo la barra
    # actual: al usarse recién tras el cierre de esa barra no hay fuga de
    # información futura.
    atr = rng.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(
        {
            "rango": rng,
            "rango_medio_previo": avg_rng_prev,
            "ratio_expansion": rng_ratio,
            "pos_cierre_en_rango": close_pos,
            "retorno_barra": bar_ret,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_rango, n_atr, hold_bars, stop_atr):
    ind = indicators(df, k_rango, n_atr, hold_bars, stop_atr)

    cond_expansion = ind["ratio_expansion"] > k_rango
    cond_rechazo = ind["pos_cierre_en_rango"] < 0.33
    cond_negativa = ind["retorno_barra"] < 0

    signal = (cond_expansion & cond_rechazo & cond_negativa).fillna(False)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    signal_vals = signal.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    target = np.nan
    stop = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            exit_now = False

            if not np.isnan(close[i]):
                if close[i] > target:
                    exit_now = True
                elif close[i] < stop:
                    exit_now = True

            if not exit_now and bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_bar = -1
                target = np.nan
                stop = np.nan
        else:
            # La señal se confirma con la barra i-1 (ya cerrada); la compra
            # se ejecuta en la apertura de la barra siguiente, i.
            if i > 0 and signal_vals[i - 1] and not np.isnan(atr[i - 1]):
                entries[i] = True
                in_position = True
                entry_bar = i
                target = high[i - 1]
                stop = low[i - 1] - stop_atr * atr[i - 1]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits