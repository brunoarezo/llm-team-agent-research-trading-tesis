import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (1, 2, "int"),   # 1 = martes, 2 = miercoles (ISO weekday: lunes=0)
    "hora_entrada": (6, 14, "int"),  # hora del dia (0-23) en la que se abre la entrada
    "n_ma": (10, 100, "int"),        # longitud de la media movil de tendencia (en barras cerradas)
    "hold_bars": (2, 12, "int"),     # barras que se mantiene la posicion tras la entrada
}


def indicators(df, dia_objetivo, hora_entrada, n_ma, hold_bars):
    close = df["close"]

    # Media movil de tendencia calculada solo con barras cerradas (shift(1) evita
    # usar la propia barra actual en su calculo).
    ma_tendencia = close.shift(1).rolling(window=n_ma, min_periods=n_ma).mean()

    idx = df.index
    dia_semana = pd.Series(idx.dayofweek, index=idx)
    hora = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=df.index)
    out["ma_tendencia"] = ma_tendencia
    out["close_prev"] = close.shift(1)
    out["dia_semana"] = dia_semana
    out["hora"] = hora
    out["por_encima_ma"] = out["close_prev"] > out["ma_tendencia"]
    return out


def generate_signals(df, dia_objetivo, hora_entrada, n_ma, hold_bars):
    close = df["close"]
    idx = df.index

    close_prev = close.shift(1)
    ma_tendencia = close_prev.rolling(window=n_ma, min_periods=n_ma).mean()

    dia_semana = pd.Series(idx.dayofweek, index=idx)
    hora = pd.Series(idx.hour, index=idx)
    fecha = pd.Series(idx.date, index=idx)

    es_dia_objetivo = dia_semana == dia_objetivo
    es_hora_entrada = hora == hora_entrada
    filtro_tendencia = close_prev > ma_tendencia

    entries = (es_dia_objetivo & es_hora_entrada & filtro_tendencia).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    fecha_arr = fecha.to_numpy()

    for pos in entry_positions:
        target_pos = pos + hold_bars
        dia_entrada = fecha_arr[pos]

        # Buscar la barra de salida sin sobrepasar nunca el final del dia de calendario
        # de la entrada: si target_pos cae en otro dia (o fuera de rango), se recorta
        # a la ultima barra disponible dentro del mismo dia de calendario.
        if target_pos < n and fecha_arr[target_pos] == dia_entrada:
            exit_pos = target_pos
        else:
            limite = min(target_pos, n - 1)
            exit_pos = limite
            while exit_pos > pos and fecha_arr[exit_pos] != dia_entrada:
                exit_pos -= 1
            if exit_pos <= pos:
                # No hay barra valida posterior dentro del mismo dia: usar la ultima
                # barra del dia (que podria coincidir con la propia entrada si es
                # la ultima barra del dia).
                exit_pos = pos
                j = pos + 1
                while j < n and fecha_arr[j] == dia_entrada:
                    exit_pos = j
                    j += 1

        exits.iloc[exit_pos] = True

    return entries, exits