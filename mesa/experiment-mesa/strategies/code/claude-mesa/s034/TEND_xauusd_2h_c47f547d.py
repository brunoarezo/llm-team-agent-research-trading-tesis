import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ventana": (6, 30, "int"),
    "umbral_entrada": (0.4, 0.85, "float"),
    "hold_min": (2, 16, "int"),
}


def indicators(df, n_ventana, umbral_entrada, hold_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Punto medio de la barra ANTERIOR (nunca de la actual).
    m_prev = (high.shift(1) + low.shift(1)) / 2.0

    # Hora del bróker de cada barra, y de la barra anterior.
    hour = pd.Series(df.index.hour, index=df.index, dtype="float64")
    hour_prev = hour.shift(1)

    # Binario: 1 si close[i] > m[i-1], 0 en cualquier otro caso (incluido empate
    # o m_prev indefinido en la primera barra).
    b = (close > m_prev).astype(float)
    b = b.where(m_prev.notna(), 0.0)

    # Neutralización del parón de mantenimiento: si la barra i-1 tiene hora 0,
    # b[i] = 0 (sin descartar barras, sin tocar el denominador de la cuota).
    b = b.where(hour_prev != 0, 0.0)
    b = b.where(hour_prev.notna(), b)  # hour_prev NaN solo en la primera barra

    # b[0] = 0 por definición explícita.
    b.iloc[0] = 0.0

    # cuota[i]: media móvil de b sobre n_ventana barras, INCLUYENDO la propia
    # barra i, denominador siempre n_ventana (NaN hasta que hay ventana completa).
    cuota = b.rolling(window=n_ventana, min_periods=n_ventana).mean()

    out = pd.DataFrame(
        {
            "m_prev": m_prev,
            "hour": hour,
            "b": b,
            "cuota": cuota,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ventana, umbral_entrada, hold_min):
    ind = indicators(df, n_ventana, umbral_entrada, hold_min)
    cuota = ind["cuota"]
    hour = ind["hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max = hold_min + 12  # desplazamiento fijo literal, no es parámetro libre
    umbral_salida = 0.38

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida ya disparada pero diferida por hora del bróker == 0

    cuota_vals = cuota.values
    hour_vals = hour.values

    for i in range(n):
        if not in_position:
            c = cuota_vals[i]
            if not np.isnan(c) and c >= umbral_entrada and hour_vals[i] != 0:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
            continue

        bars_held = i - entry_idx

        # Tenencia mínima libre de cualquier causa de liquidación.
        if bars_held < hold_min:
            continue

        if pending_exit:
            # Salida diferida: se ejecuta en la primera barra posterior con
            # hora distinta de 0; el contador de tenencia NO se reinicia.
            if hour_vals[i] != 0:
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
            continue

        c = cuota_vals[i]
        cond_cuota = (not np.isnan(c)) and c <= umbral_salida
        cond_tiempo = bars_held >= hold_max

        if cond_cuota or cond_tiempo:
            if hour_vals[i] != 0:
                exits.iloc[i] = True
                in_position = False
            else:
                pending_exit = True

    return entries, exits