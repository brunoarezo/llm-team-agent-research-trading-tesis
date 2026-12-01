import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (4, 10, "int"),
    "ancho_ventana": (4, 10, "int"),
    "n_tendencia": (10, 60, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, hora_inicio, ancho_ventana, n_tendencia, hold_bars):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    hora_fin = (hora_inicio + ancho_ventana) % 24
    if hora_fin > hora_inicio:
        en_ventana = (hora >= hora_inicio) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_inicio) | (hora < hora_fin)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["en_ventana"] = en_ventana.astype(float)
    out["close_prev"] = close.shift(1)
    out["close_prev2"] = close.shift(2)
    return out


def generate_signals(df, hora_inicio, ancho_ventana, n_tendencia, hold_bars):
    close = df["close"]

    ind = indicators(df, hora_inicio, ancho_ventana, n_tendencia, hold_bars)
    sma_tendencia = ind["sma_tendencia"]
    en_ventana = ind["en_ventana"].astype(bool)

    # Todas las condiciones evaluadas sobre barras cerradas, desplazadas una barra
    close_shift1 = close.shift(1)
    sma_shift1 = sma_tendencia.shift(1)
    en_ventana_shift1 = en_ventana.shift(1).fillna(False).astype(bool)

    close_prev = close.shift(2)   # cierre de la barra previa (respecto a la señal)
    close_prev2 = close.shift(3)  # cierre de dos barras antes

    estructura_alcista = close_shift1 > sma_shift1
    retroceso = close_prev < close_prev2

    entries = en_ventana_shift1 & estructura_alcista & retroceso
    entries = entries.fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    sma_vals = sma_tendencia.to_numpy()

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_marcada = False
        for j in range(i + 1, limite_tiempo + 1):
            # Ruptura de estructura: cierre por debajo de la media de tendencia
            if not np.isnan(sma_vals[j]) and close_vals[j] < sma_vals[j]:
                exit_arr[j] = True
                salida_marcada = True
                break
        if not salida_marcada:
            exit_arr[limite_tiempo] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits