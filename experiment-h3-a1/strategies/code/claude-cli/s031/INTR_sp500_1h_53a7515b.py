import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (14, 16, "int"),
    "n_tend": (20, 120, "int"),
    "hold_n": (1, 4, "int"),
    "stop_pct": (0.003, 0.02, "float"),
}


def indicators(df, hora_cierre, n_tend, hold_n, stop_pct):
    out = pd.DataFrame(index=df.index)

    horas = df.index.hour
    dias = df.index.normalize()

    out["hora"] = horas
    out["dia"] = dias

    # open de la primera barra de la sesion de contado de cada dia
    open_sesion = df.groupby(dias)["open"].transform("first")
    out["open_sesion"] = open_sesion

    # close de la barra previa
    out["close_prev"] = df["close"].shift(1)

    # tendencia: media movil simple de n_tend barras sobre el close (solo pasado)
    out["sma_tend"] = df["close"].rolling(window=n_tend, min_periods=n_tend).mean()
    out["sma_tend_prev"] = out["sma_tend"].shift(1)

    # sesion llegada debil: close previo por debajo de la apertura de la sesion del mismo dia
    out["sesion_debil"] = out["close_prev"] < out["open_sesion"]

    # filtro de tendencia: close previo por encima de la sma
    out["sobre_tendencia"] = out["close_prev"] > out["sma_tend_prev"]

    # marca de barra de cierre (dentro de ventana de 2h alrededor del hora_cierre para DST)
    out["es_barra_cierre"] = (horas == hora_cierre) | (horas == hora_cierre - 1)

    return out


def generate_signals(df, hora_cierre, n_tend, hold_n, stop_pct):
    ind = indicators(df, hora_cierre, n_tend, hold_n, stop_pct)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    condicion_entrada = (
        ind["es_barra_cierre"]
        & ind["sesion_debil"]
        & ind["sobre_tendencia"]
        & ind["close_prev"].notna()
        & ind["sma_tend_prev"].notna()
    )

    entries = condicion_entrada.copy()

    n = len(df)
    close = df["close"].values
    entry_idx = np.where(entries.values)[0]

    exit_arr = np.zeros(n, dtype=bool)

    for idx in entry_idx:
        precio_entrada = close[idx]
        stop_price = precio_entrada * (1 - stop_pct)
        salida_programada = idx + hold_n
        limite = min(salida_programada, n - 1)

        # recorrer barras posteriores a la entrada buscando stop anticipado
        salida_idx = None
        for j in range(idx + 1, limite + 1):
            if close[j] < stop_price:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite

        exit_arr[salida_idx] = True

    exits = pd.Series(exit_arr, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits