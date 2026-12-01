import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (50, 200, "int"),
    "retro_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "entrada_atr": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_largo, retro_n, atr_n, entrada_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    min_low_retro = low.rolling(retro_n, min_periods=retro_n).min()
    max_high_retro = high.rolling(retro_n, min_periods=retro_n).max()

    dist_atr = (close - min_low_retro) / atr

    tendencia_alcista = close > sma_largo

    out = pd.DataFrame(
        {
            "sma_largo": sma_largo,
            "atr": atr,
            "min_low_retro": min_low_retro,
            "max_high_retro": max_high_retro,
            "dist_atr": dist_atr,
            "tendencia_alcista": tendencia_alcista.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_largo, retro_n, atr_n, entrada_atr, hold_max):
    close = df["close"]

    ind = indicators(df, ma_largo, retro_n, atr_n, entrada_atr, hold_max)

    sma_largo = ind["sma_largo"]
    dist_atr = ind["dist_atr"]
    max_high_retro = ind["max_high_retro"]

    tendencia_alcista = close > sma_largo
    cerca_del_minimo = dist_atr < entrada_atr

    entries = (tendencia_alcista & cerca_del_minimo).fillna(False)

    # Referencia del maximo de retroceso previo a la entrada: usamos el valor
    # de max_high_retro en la barra de entrada (calculado solo con barras
    # anteriores, ya que rolling() no incluye informacion futura) y lo
    # mantenemos fijo hasta que se dispare la salida por ruptura.
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_largo.to_numpy()
    max_high_arr = max_high_retro.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    barra_entrada = -1
    nivel_salida = np.nan

    for i in range(n):
        if in_position:
            barras_en_pos = i - barra_entrada
            salida_ruptura = (not np.isnan(nivel_salida)) and (close_arr[i] > nivel_salida)
            salida_tiempo = barras_en_pos >= hold_max
            salida_tendencia = (not np.isnan(sma_arr[i])) and (close_arr[i] < sma_arr[i])

            if salida_ruptura or salida_tiempo or salida_tendencia:
                exits_arr[i] = True
                in_position = False
                barra_entrada = -1
                nivel_salida = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            barra_entrada = i
            nivel_salida = max_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits