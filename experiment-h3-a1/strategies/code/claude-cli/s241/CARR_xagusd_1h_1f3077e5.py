import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "n_prev": (5, 30, "int"),
    "n_estructura": (10, 60, "int"),
    "margen": (0.0, 3.0, "float"),
    "hold_bars": (1, 24, "int"),
}


def indicators(df, hora_entrada, n_prev, n_estructura, margen, hold_bars):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Volumen de tics acumulado en las n_prev barras PREVIAS a la actual
    # (se calcula sobre la ventana que termina en la barra anterior).
    vol_sum_prev = volume.rolling(n_prev).sum().shift(1)

    # Ventana de referencia para la mediana del volumen, derivada de n_prev
    # (sesión "tranquila" se mide contra un histórico varias veces más largo).
    n_med = int(n_prev * 6)
    vol_mediana = vol_sum_prev.rolling(n_med, min_periods=n_prev).median()

    # Mínimo estructural de las n_estructura barras previas a la actual.
    min_estructura = low.rolling(n_estructura).min().shift(1)
    umbral_estructura = min_estructura * (1.0 + margen / 100.0)

    close_prev = close.shift(1)

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["vol_sum_prev"] = vol_sum_prev
    out["vol_mediana"] = vol_mediana
    out["min_estructura"] = min_estructura
    out["umbral_estructura"] = umbral_estructura
    out["close_prev"] = close_prev
    out["hora"] = hora
    out["es_hora_entrada"] = (hora == hora_entrada).astype(float)
    return out


def generate_signals(df, hora_entrada, n_prev, n_estructura, margen, hold_bars):
    ind = indicators(df, hora_entrada, n_prev, n_estructura, margen, hold_bars)

    cond_hora = ind["es_hora_entrada"] > 0.5
    cond_volumen_contenido = ind["vol_sum_prev"] < ind["vol_mediana"]
    cond_no_capitulacion = ind["close_prev"] > ind["umbral_estructura"]

    entries = cond_hora & cond_volumen_contenido & cond_no_capitulacion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_idx = entry_idx + hold_bars
    exit_idx = exit_idx[exit_idx < n]
    exits.iloc[exit_idx] = True

    return entries, exits