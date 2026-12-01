import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (0, 6, "int"),
    "ancho_horas": (1, 5, "int"),
    "k_umbral": (0.5, 3.0, "float"),
    "n_periodos": (10, 80, "int"),
    "hold_bars": (2, 20, "int"),
}


def _franja_mask(idx, hora_inicio, ancho_horas):
    hora_inicio = int(hora_inicio) % 24
    ancho_horas = int(ancho_horas)
    horas = idx.hour
    inicio = hora_inicio
    fin = (hora_inicio + ancho_horas) % 24
    if inicio < fin:
        return (horas >= inicio) & (horas < fin)
    else:
        # franja que cruza medianoche
        return (horas >= inicio) | (horas < fin)


def indicators(df, hora_inicio, ancho_horas, k_umbral, n_periodos, hold_bars):
    n_periodos = int(n_periodos)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    prev_close = close.shift(1)

    ret = close.pct_change()

    # True range clásico, solo con datos de la barra actual y el cierre previo
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    mediana_tr = tr.rolling(n_periodos, min_periods=n_periodos).median()

    en_franja = pd.Series(
        _franja_mask(df.index, hora_inicio, ancho_horas), index=df.index
    )

    # volumen de tics: usamos la columna volume como proxy de actividad
    vol_franja = volume.where(en_franja)
    mediana_vol_franja = vol_franja.rolling(
        n_periodos, min_periods=max(5, n_periodos // 4)
    ).median()
    mediana_vol_franja = mediana_vol_franja.ffill()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["tr"] = tr
    out["mediana_tr"] = mediana_tr
    out["en_franja"] = en_franja
    out["volume"] = volume
    out["mediana_vol_franja"] = mediana_vol_franja
    out["recuperacion_nivel"] = prev_close
    return out


def generate_signals(df, hora_inicio, ancho_horas, k_umbral, n_periodos, hold_bars):
    hold_bars = int(hold_bars)
    ind = indicators(df, hora_inicio, ancho_horas, k_umbral, n_periodos, hold_bars)

    ret = ind["ret"]
    tr = ind["tr"]
    mediana_tr = ind["mediana_tr"]
    en_franja = ind["en_franja"]
    volume = ind["volume"]
    mediana_vol_franja = ind["mediana_vol_franja"]

    desplazamiento_fuerte = (ret < 0) & (tr > (k_umbral * mediana_tr))
    volumen_bajo = volume < mediana_vol_franja

    senal_barra_cerrada = en_franja & desplazamiento_fuerte & volumen_bajo
    senal_barra_cerrada = senal_barra_cerrada.fillna(False)

    # Entrada en la apertura de la barra SIGUIENTE a la señal (ya cerrada)
    entries = senal_barra_cerrada.shift(1, fill_value=False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    close_arr = df["close"].to_numpy()
    prev_close_signal_arr = ind["recuperacion_nivel"].to_numpy()
    entries_arr = entries.to_numpy()

    entry_idx = np.flatnonzero(entries_arr)
    for i in entry_idx:
        nivel_recuperacion = prev_close_signal_arr[i]  # cierre previo a la barra de señal
        limite = min(n - 1, i + hold_bars)
        salida_marcada = False
        for j in range(i, limite + 1):
            if j == i:
                continue
            if not np.isnan(nivel_recuperacion) and close_arr[j] >= nivel_recuperacion:
                exit_arr[j] = True
                salida_marcada = True
                break
        if not salida_marcada:
            exit_arr[limite] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits