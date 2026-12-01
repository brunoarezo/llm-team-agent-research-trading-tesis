import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2, 8, "int"),               # barras de la caída (~4-16h en TF de 2h)
    "m": (1.0, 4.0, "float"),         # múltiplo de sigma para el umbral de caída anormal
    "sigma_window": (100, 400, "int"),# barras cerradas para estimar la volatilidad de régimen
    "N": (200, 800, "int"),           # barras para la media móvil de tendencia larga
    "h": (4, 24, "int"),              # barras máximas en posición (horizonte de salida por tiempo)
}


def indicators(df, k, m, sigma_window, N, h):
    close = df["close"]
    low = df["low"]

    # Retorno logarítmico de 2h, solo con información hasta la barra actual.
    log_return = np.log(close / close.shift(1))

    # Sigma de régimen: desviación típica de los retornos log sobre las
    # 'sigma_window' barras cerradas ANTERIORES a la barra actual (se usa
    # shift(1) para que la propia caída que estamos evaluando no infle el
    # sigma con el que la juzgamos).
    sigma = log_return.shift(1).rolling(sigma_window).std()

    # Retorno acumulado de las últimas k barras cerradas (incluye la actual).
    cum_return_k = log_return.rolling(k).sum()

    # Umbral dinámico de caída anormal, en función del régimen de volatilidad.
    threshold = -m * sigma * np.sqrt(k)

    # Filtro de tendencia larga.
    sma_N = close.rolling(N).mean()

    # Referencias fijadas en la barra de la señal, usadas luego en las salidas:
    # close previo al inicio de la caída de k barras, y mínimo de esas k barras.
    close_prev_k = close.shift(k)
    min_low_k = low.rolling(k).min()

    out = pd.DataFrame(
        {
            "log_return": log_return,
            "sigma": sigma,
            "cum_return_k": cum_return_k,
            "threshold": threshold,
            "sma_N": sma_N,
            "close_prev_k": close_prev_k,
            "min_low_k": min_low_k,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, m, sigma_window, N, h):
    close = df["close"]
    ind = indicators(df, k, m, sigma_window, N, h)

    cond_fall = ind["cum_return_k"] < ind["threshold"]
    cond_trend = close > ind["sma_N"]

    valid = (
        ind["cum_return_k"].notna()
        & ind["threshold"].notna()
        & ind["sma_N"].notna()
        & ind["close_prev_k"].notna()
        & ind["min_low_k"].notna()
    )

    entry_signal = (cond_fall & cond_trend & valid).to_numpy()
    close_arr = close.to_numpy()
    target_arr = ind["close_prev_k"].to_numpy()
    invalid_arr = ind["min_low_k"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target_price = np.nan
    invalidation_price = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_arr[i]
            exit_now = False

            if c >= target_price:
                exit_now = True
            elif bars_held >= h:
                exit_now = True
            elif c < invalidation_price:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                target_price = np.nan
                invalidation_price = np.nan
        else:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                target_price = target_arr[i]
                invalidation_price = invalid_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits