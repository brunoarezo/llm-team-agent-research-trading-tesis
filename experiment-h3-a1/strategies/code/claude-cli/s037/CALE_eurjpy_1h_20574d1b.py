import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (1, 4, "int"),      # 0=lunes ... 4=viernes (parametrizamos entre martes y viernes)
    "hora_entrada": (10, 17, "int"),   # hora de cierre de barra (UTC), tarde europea
    "n_conf": (2, 12, "int"),          # barras de confirmacion de momentum no negativo
    "hold_bars": (2, 20, "int"),       # barras que se mantiene la posicion
}


def indicators(df, dia_entrada, hora_entrada, n_conf, hold_bars):
    close = df["close"]

    # Retorno acumulado de las ultimas n_conf barras cerradas (momentum de confirmacion)
    ret_acum = close.pct_change(n_conf)

    # Minimo de las n_conf barras previas (excluyendo la barra actual) -> nivel de stop
    min_prev = df["low"].shift(1).rolling(window=n_conf, min_periods=n_conf).min()

    dow = df.index.dayofweek
    hour = df.index.hour

    es_dia = (dow == dia_entrada).astype(int)
    es_hora = (hour == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["min_prev"] = min_prev
    out["es_dia"] = es_dia
    out["es_hora"] = es_hora
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_conf, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, n_conf, hold_bars)

    close = df["close"]

    condicion_calendario = (df.index.dayofweek == dia_entrada) & (df.index.hour == hora_entrada)
    condicion_momentum = ind["ret_acum"] >= 0

    entries = condicion_calendario & condicion_momentum
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        stop_level = ind["min_prev"].iloc[pos]

        exit_by_time = pos + hold_bars
        exit_pos = None

        # Buscar salida anticipada: precio cierra por debajo del minimo de las n_conf barras previas
        end_scan = min(exit_by_time, n - 1)
        if not np.isnan(stop_level):
            for j in range(pos + 1, end_scan + 1):
                if close.iloc[j] < stop_level:
                    exit_pos = j
                    break

        if exit_pos is None:
            exit_pos = exit_by_time

        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits