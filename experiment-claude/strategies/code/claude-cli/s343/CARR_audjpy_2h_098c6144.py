import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),      # hora UTC de inicio de la ventana asiática de recomposición
    "ventana_horas": (2, 8, "int"),     # ancho de la ventana horaria de entrada (horas UTC)
    "umbral_rango": (0.15, 0.55, "float"),  # fracción mínima del rango previo para no considerarlo "tercio bajo"
    "n_ma": (5, 40, "int"),             # periodo de la media móvil de filtro de liquidación de carry
    "hold_bars": (3, 8, "int"),         # barras de 2h que se mantiene la posición
}


def indicators(df, hora_entrada, ventana_horas, umbral_rango, n_ma, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de filtro (usa solo barras cerradas hasta la actual, incluida)
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # Posición del cierre de la barra PREVIA dentro de su propio rango (0 = mínimo, 1 = máximo)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)
    prev_rango = (prev_high - prev_low).replace(0, np.nan)
    pos_en_rango_previo = (prev_close - prev_low) / prev_rango

    # Hora (UTC) de apertura de cada barra y si cae en la ventana asiática configurada
    hora = pd.Series(df.index.hour, index=df.index)
    offset = (hora - hora_entrada) % 24
    en_ventana_asia = (offset < ventana_horas).astype(float)

    distancia_a_ma = close - ma

    out = pd.DataFrame(
        {
            "ma": ma,
            "pos_en_rango_previo": pos_en_rango_previo,
            "distancia_a_ma": distancia_a_ma,
            "hora_apertura": hora.astype(float),
            "en_ventana_asia": en_ventana_asia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ventana_horas, umbral_rango, n_ma, hold_bars):
    ind = indicators(df, hora_entrada, ventana_horas, umbral_rango, n_ma, hold_bars)

    en_ventana = ind["en_ventana_asia"] > 0.5
    no_tercio_bajo = ind["pos_en_rango_previo"] >= umbral_rango
    sobre_ma = df["close"] > ind["ma"]

    raw_entry = (en_ventana & no_tercio_bajo & sobre_ma).fillna(False).to_numpy()
    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_bar = -1
    entry_low = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_bar
            if close_vals[i] < entry_low:
                exits[i] = True
                in_pos = False
            elif bars_held >= hold_bars:
                exits[i] = True
                in_pos = False

        if (not in_pos) and raw_entry[i]:
            entries[i] = True
            in_pos = True
            entry_bar = i
            entry_low = low_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits