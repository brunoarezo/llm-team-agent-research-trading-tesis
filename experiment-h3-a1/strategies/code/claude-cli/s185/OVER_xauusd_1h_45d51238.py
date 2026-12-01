import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),          # hora UTC del cierre del contado americano (bar de entrada)
    "horas_hasta_salida": (1, 12, "int"),   # horas hasta la reapertura asiática (bar de salida / hold máximo)
    "n_rango": (5, 60, "int"),              # nº de barras para medir el rango reciente
    "umbral_pos": (0.05, 0.5, "float"),     # posición máxima del cierre dentro del rango (cuartil inferior ~0.25)
    "n_tendencia": (10, 100, "int"),        # periodo de la media móvil de sesgo estructural
}


def indicators(df, hora_cierre, horas_hasta_salida, n_rango, umbral_pos, n_tendencia):
    high_n = df["high"].rolling(n_rango, min_periods=n_rango).max()
    low_n = df["low"].rolling(n_rango, min_periods=n_rango).min()
    rango = high_n - low_n
    rango_seguro = rango.replace(0.0, np.nan)
    pos_en_rango = (df["close"] - low_n) / rango_seguro

    ma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    hora_salida = (hora_cierre + horas_hasta_salida) % 24

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["rango"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["ma_tendencia"] = ma_tendencia
    out["hora"] = hora
    out["hora_salida"] = hora_salida
    return out


def generate_signals(df, hora_cierre, horas_hasta_salida, n_rango, umbral_pos, n_tendencia):
    ind = indicators(df, hora_cierre, horas_hasta_salida, n_rango, umbral_pos, n_tendencia)

    hora_salida = (hora_cierre + horas_hasta_salida) % 24
    hold_max = horas_hasta_salida  # timeframe 1h -> barras hasta la reapertura asiática

    es_hora_cierre = ind["hora"] == hora_cierre
    es_hora_salida = ind["hora"] == hora_salida
    cierre_debil = ind["pos_en_rango"] <= umbral_pos
    sesgo_alcista = df["close"] > ind["ma_tendencia"]

    condicion_entrada = (es_hora_cierre & cierre_debil & sesgo_alcista).fillna(False)

    n = len(df)
    horas_arr = ind["hora"].to_numpy()
    cond_arr = condicion_entrada.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if horas_arr[i] == hora_salida or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and cond_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits