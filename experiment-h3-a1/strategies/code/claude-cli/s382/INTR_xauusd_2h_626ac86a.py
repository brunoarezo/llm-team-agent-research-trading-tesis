import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 12, "int"),
    "hold_barras": (2, 8, "int"),
    "n_filtro": (5, 40, "int"),
    "mult_rango": (1.2, 4.0, "float"),
}


def indicators(df, hora_entrada, hold_barras, n_filtro, mult_rango):
    out = pd.DataFrame(index=df.index)

    rango = (df["high"] - df["low"]).astype(float)

    max_prev_n = df["high"].rolling(n_filtro, min_periods=n_filtro).max().shift(1)
    mediana_rango_n = rango.rolling(n_filtro, min_periods=n_filtro).median().shift(1)

    close_prev = df["close"].shift(1)
    rango_prev = rango.shift(1)

    hora_barra = df.index.hour

    out["max_prev_n"] = max_prev_n
    out["mediana_rango_n"] = mediana_rango_n
    out["close_prev"] = close_prev
    out["rango_prev"] = rango_prev
    out["hora_barra"] = hora_barra
    out["es_hora_entrada"] = (hora_barra == hora_entrada).astype(int)

    return out


def generate_signals(df, hora_entrada, hold_barras, n_filtro, mult_rango):
    ind = indicators(df, hora_entrada, hold_barras, n_filtro, mult_rango)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_hora = ind["es_hora_entrada"].astype(bool).values
    close_prev = ind["close_prev"].values
    max_prev_n = ind["max_prev_n"].values
    rango_prev = ind["rango_prev"].values
    mediana_rango_n = ind["mediana_rango_n"].values
    highs = df["high"].values

    filtro_no_extension = close_prev < max_prev_n
    filtro_no_panico = rango_prev <= (mult_rango * mediana_rango_n)

    datos_validos = (
        ~np.isnan(close_prev)
        & ~np.isnan(max_prev_n)
        & ~np.isnan(rango_prev)
        & ~np.isnan(mediana_rango_n)
    )

    entry_cond = es_hora & filtro_no_extension & filtro_no_panico & datos_validos

    in_position = False
    entry_idx = -1
    entry_max_prev_n = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_max_prev_n = max_prev_n[i]
        else:
            barras_transcurridas = i - entry_idx
            toco_max_previo = (not np.isnan(entry_max_prev_n)) and (
                highs[i] >= entry_max_prev_n
            )
            tiempo_cumplido = barras_transcurridas >= hold_barras

            if toco_max_previo or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_max_prev_n = np.nan

    return entries, exits