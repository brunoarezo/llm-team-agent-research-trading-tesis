import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "n_solape": (2, 6, "int"),
    "pct_rango": (0.15, 0.5, "float"),
    "umbral_retorno": (0.0, 1.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_cierre, n_solape, pct_rango, umbral_retorno, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Posicion del cierre dentro del rango de la propia barra (0 = minimo, 1 = maximo).
    rango = (high - low).replace(0, np.nan)
    pos_rango = (close - low) / rango

    # Retorno acumulado en las n_solape barras YA CERRADAS previas a la barra actual
    # (ventana solapada con la sesion de Nueva York). Usa exclusivamente shift(1) y
    # shift(1 + n_solape), ambos estrictamente anteriores a la barra en curso.
    ret_solape = (close.shift(1) - close.shift(1 + n_solape)) / close.shift(1 + n_solape)
    ret_solape_pct = ret_solape * 100.0

    hora = pd.Series(df.index.hour, index=df.index, dtype=float)

    out = pd.DataFrame(
        {
            "pos_rango": pos_rango,
            "ret_solape_pct": ret_solape_pct,
            "hora": hora,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, n_solape, pct_rango, umbral_retorno, hold_bars):
    ind = indicators(df, hora_cierre, n_solape, pct_rango, umbral_retorno, hold_bars)

    close = df["close"]
    high = df["high"]

    es_barra_cierre = ind["hora"] == float(hora_cierre)
    tercio_inferior = ind["pos_rango"] <= pct_rango
    sesion_venia_alcista = ind["ret_solape_pct"] > umbral_retorno

    entry_cond = (es_barra_cierre & tercio_inferior & sesion_venia_alcista).fillna(False)

    n = len(df)
    entry_cond_vals = entry_cond.to_numpy()
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    max_barra_entrada = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            supera_maximo_entrada = close_vals[i] > max_barra_entrada
            cumplio_plazo = barras_transcurridas >= hold_bars
            if supera_maximo_entrada or cumplio_plazo:
                exits_arr[i] = True
                en_posicion = False

        if (not en_posicion) and entry_cond_vals[i]:
            entries_arr[i] = True
            en_posicion = True
            barra_entrada = i
            max_barra_entrada = high_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits