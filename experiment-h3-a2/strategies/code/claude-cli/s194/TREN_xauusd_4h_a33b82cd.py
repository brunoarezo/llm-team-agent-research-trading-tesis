import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_rapida": (20, 80, "int"),
    "sma_lenta": (120, 260, "int"),
    "ventana_retroceso": (5, 20, "int"),
    "atr_periodo": (7, 21, "int"),
    "barras_max": (10, 35, "int"),
}


def indicators(df, sma_rapida, sma_lenta, ventana_retroceso, atr_periodo, barras_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(sma_rapida).mean()
    sma_slow = close.rolling(sma_lenta).mean()

    max_high_n = high.rolling(ventana_retroceso).max()
    min_low_n = low.rolling(ventana_retroceso).min()
    rango_n = max_high_n - min_low_n
    nivel_50 = max_high_n - 0.5 * rango_n

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    tendencia_alcista = (sma_fast > sma_slow).astype(int)
    retroceso_superficial = ((close < max_high_n) & (close > nivel_50)).astype(int)
    vela_alcista = (close > df["open"]).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["max_high_n"] = max_high_n
    out["min_low_n"] = min_low_n
    out["nivel_50"] = nivel_50
    out["atr"] = atr
    out["tendencia_alcista"] = tendencia_alcista
    out["retroceso_superficial"] = retroceso_superficial
    out["vela_alcista"] = vela_alcista

    return out


def generate_signals(df, sma_rapida, sma_lenta, ventana_retroceso, atr_periodo, barras_max):
    ind = indicators(df, sma_rapida, sma_lenta, ventana_retroceso, atr_periodo, barras_max)

    close = df["close"]

    condicion_entrada = (
        (ind["sma_fast"] > ind["sma_slow"])
        & (close < ind["max_high_n"])
        & (close > ind["nivel_50"])
        & (close > df["open"])
    )
    condicion_entrada = condicion_entrada.fillna(False)

    # La señal se genera al cierre de t y la ejecución ocurre en t+1
    # (el motor de backtest se encarga de abrir en la siguiente apertura;
    # aquí solo marcamos la barra de la señal confirmada).
    entries = condicion_entrada

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    min_low_n_arr = ind["min_low_n"].to_numpy()
    max_high_n_arr = ind["max_high_n"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    for i in entry_idx:
        # la posición se abre en la apertura de i+1; si no hay barra siguiente, no hay operación
        entrada_pos = i + 1
        if entrada_pos >= n:
            continue

        stop_estructura = min_low_n_arr[i]
        objetivo = max_high_n_arr[i] + 1.0 * atr_arr[i]

        if np.isnan(stop_estructura) or np.isnan(objetivo):
            continue

        limite_barras = min(entrada_pos + barras_max, n - 1)

        for j in range(entrada_pos, limite_barras + 1):
            salida_estructura = close_arr[j] < stop_estructura
            salida_objetivo = close_arr[j] > objetivo
            salida_tiempo = j >= entrada_pos + barras_max

            if salida_estructura or salida_objetivo or salida_tiempo:
                exits.iloc[j] = True
                break

    return entries, exits