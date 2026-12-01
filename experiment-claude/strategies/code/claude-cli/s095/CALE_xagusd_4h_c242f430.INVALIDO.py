import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 0, "int"),      # 0 = lunes (fijo, ver nota abajo)
    "dia_salida": (2, 4, "int"),       # dia de la semana de salida forzada (miercoles..viernes)
    "hold_bars": (3, 30, "int"),       # barras maximas de 4h en la posicion
    "n_media": (4, 20, "int"),         # barras diarias equivalentes para la media
    "hora_entrada": (0, 20, "int"),    # hora (UTC, en horas) de la barra de cierre de entrada
}


def _bars_per_day(df):
    # Detecta cuantas barras de 4h caben en un dia segun el indice real.
    idx = df.index
    if len(idx) < 2:
        return 6
    deltas = idx.to_series().diff().dropna()
    if deltas.empty:
        return 6
    step = deltas.median()
    step_hours = step.total_seconds() / 3600.0
    if step_hours <= 0:
        return 6
    bpd = int(round(24.0 / step_hours))
    return max(bpd, 1)


def indicators(df, dia_entrada, dia_salida, hold_bars, n_media, hora_entrada):
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    bpd = _bars_per_day(df)
    ventana = max(int(n_media) * bpd, 1)

    # Media movil de cierres calculada solo con barras ya cerradas (shift(1)
    # para no incluir la barra actual en su propia referencia).
    media_close = close.rolling(window=ventana, min_periods=ventana).mean().shift(1)

    # Ultimo cierre disponible del viernes (dia_semana == 4), propagado hacia
    # adelante sin usar informacion futura (ffill solo mira hacia atras).
    es_viernes = (dow == 4)
    viernes_close = close.where(es_viernes)
    viernes_close_ffill = viernes_close.ffill()
    # Se compara el viernes previo (ya cerrado) contra la media tambien previa:
    # ambos quedan desfasados una barra para evitar leakage intradiario.
    viernes_close_prev = viernes_close_ffill.shift(1)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["media_close"] = media_close
    out["viernes_close_prev"] = viernes_close_prev
    out["condicion_bajo_media"] = (viernes_close_prev < media_close).astype(float)
    return out


def generate_signals(df, dia_entrada, dia_salida, hold_bars, n_media, hora_entrada):
    ind = indicators(df, dia_entrada, dia_salida, hold_bars, n_media, hora_entrada)
    dow = ind["dow"]
    hour = ind["hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Hora de entrada: se toma la hora disponible en los datos mas cercana
    # (por debajo o igual) a hora_entrada dentro del dia_entrada, para que el
    # parametro hora_entrada siempre pueda mapear a una barra real existente.
    horas_disponibles = sorted(hour.unique().tolist())
    if len(horas_disponibles) == 0:
        return entries, exits
    horas_validas = [h for h in horas_disponibles if h <= hora_entrada]
    hora_objetivo = max(horas_validas) if horas_validas else min(horas_disponibles)

    es_dia_entrada = (dow == dia_entrada) & (hour == hora_objetivo)
    condicion = ind["condicion_bajo_media"].fillna(0.0).astype(bool)

    entry_mask = es_dia_entrada & condicion
    entries[:] = entry_mask.values

    # Salida: hold_bars barras despues de la entrada, o al cierre del
    # dia_salida, lo que ocurra primero. Se procesa secuencialmente sobre
    # indices (posiciones), usando solo informacion ya conocida en cada paso.
    dow_arr = dow.values
    entry_idx = np.flatnonzero(entry_mask.values)

    exit_flags = np.zeros(n, dtype=bool)
    for start in entry_idx:
        limite_hold = min(start + int(hold_bars), n - 1)
        salida_pos = limite_hold
        # Busca la primera barra, dentro de la ventana [start+1, limite_hold],
        # cuyo dia de semana sea dia_salida; si no aparece, se usa el limite.
        for pos in range(start + 1, limite_hold + 1):
            if dow_arr[pos] == dia_salida:
                salida_pos = pos
                break
        exit_flags[salida_pos] = True

    exits[:] = exit_flags

    return entries, exits