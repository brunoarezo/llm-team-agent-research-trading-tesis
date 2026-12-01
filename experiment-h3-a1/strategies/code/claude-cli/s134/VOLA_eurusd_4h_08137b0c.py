import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "base_win": (50, 300, "int"),
    "q_low": (0.05, 0.35, "float"),
    "persist": (1, 10, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, vol_n, base_win, q_low, persist, hold_bars):
    close = df["close"]

    # Retornos log de barra a barra (causal: solo usa close hasta t)
    log_ret = np.log(close / close.shift(1))

    # Volatilidad "corta" realizada: desviacion tipica de los retornos log
    vol_corta = log_ret.rolling(vol_n).std()

    # Umbral (percentil q_low) y mediana de la volatilidad corta, calculados
    # sobre una ventana trailing de base_win barras -> nunca miran al futuro.
    thresh = vol_corta.rolling(base_win).quantile(q_low)
    median_vol = vol_corta.rolling(base_win).median()

    # Sesgo de arrastre: SMA de precio (ventana fija, no es parametro libre)
    sma = close.rolling(50, min_periods=50).mean()

    contracted = (vol_corta < thresh).astype(float)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol_corta": vol_corta,
            "thresh": thresh,
            "median_vol": median_vol,
            "sma": sma,
            "contracted": contracted,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, base_win, q_low, persist, hold_bars):
    ind = indicators(df, vol_n, base_win, q_low, persist, hold_bars)
    close = df["close"]

    contracted = ind["contracted"] > 0.5
    # Contraccion sostenida durante al menos `persist` barras consecutivas
    persist_ok = (contracted.rolling(persist).sum() >= persist).fillna(False)

    bias = (close > ind["sma"]).fillna(False)

    raw_entry = (persist_ok & bias).fillna(False)
    # Señal detectada en la barra cerrada t -> se ejecuta en la apertura de t+1
    entry_signal = raw_entry.shift(1).fillna(False)

    # Salida por normalizacion de volatilidad: vol_corta vuelve por encima
    # de su mediana trailing sobre base_win barras.
    exit_vol_signal = (ind["vol_corta"] > ind["median_vol"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    exit_vol_arr = exit_vol_signal.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_vol_arr[i] or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
            continue

        if entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits