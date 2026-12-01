import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "hora_entrada": (0, 5, "int"),     # tramo de 4h del dia: 0->00h, 1->04h, ..., 5->20h
    "n_ma": (10, 100, "int"),          # periodo de la media movil de tendencia
    "r_prev": (-0.03, 0.03, "float"),  # umbral de retorno de la semana previa
    "hold_bars": (1, 12, "int"),       # barras de 4h que se mantiene la posicion
}


def _semana_periodo(index):
    # Periodo semanal (termina domingo) al que pertenece cada barra.
    return index.to_period("W")


def indicators(df, dia_entrada, hora_entrada, n_ma, r_prev, hold_bars):
    close = df["close"]

    # Media movil de tendencia (solo informacion pasada, rolling estandar).
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # Retorno de la semana ANTERIOR ya cerrada, calculado por semana completa
    # y desplazado una semana hacia adelante antes de mapearlo a cada barra.
    weeks = _semana_periodo(df.index)
    weekly_first = close.groupby(weeks).transform("first")
    weekly_last = close.groupby(weeks).transform("last")
    # Retorno de la semana a la que pertenece cada barra (usa su propia primera/ultima
    # barra de esa semana; no mira fuera de su propia semana).
    weekly_return_same_week = (weekly_last / weekly_first) - 1.0

    # Para obtener el retorno de la semana PREVIA en cada barra, agregamos por
    # semana (una fila por semana), desplazamos una posicion y mapeamos de vuelta.
    weekly_ret_by_week = weekly_return_same_week.groupby(weeks).first()
    weekly_ret_prev_by_week = weekly_ret_by_week.shift(1)
    prev_week_ret = weeks.map(weekly_ret_prev_by_week)
    prev_week_ret = pd.Series(prev_week_ret, index=df.index, dtype="float64")

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["prev_week_ret"] = prev_week_ret
    out["dayofweek"] = df.index.dayofweek.values
    out["hour"] = df.index.hour.values
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_ma, r_prev, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, n_ma, r_prev, hold_bars)

    close = df["close"]
    ma = ind["ma"]
    prev_week_ret = ind["prev_week_ret"]

    hora_objetivo = hora_entrada * 4  # tramos de 4h: 0,4,8,12,16,20

    es_dia_hora = (df.index.dayofweek == dia_entrada) & (df.index.hour == hora_objetivo)
    tendencia_ok = close > ma
    semana_flaca = prev_week_ret < r_prev

    entries = es_dia_hora & tendencia_ok & semana_flaca
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    if entries.any():
        weeks = _semana_periodo(df.index)
        pos = np.arange(n)
        # Ultima posicion (indice entero) de cada semana presente en los datos.
        week_last_pos = pd.Series(pos, index=df.index).groupby(weeks).transform("max")
        week_last_pos_arr = week_last_pos.to_numpy()

        entry_positions = np.where(entries.to_numpy())[0]
        raw_exit_positions = entry_positions + hold_bars
        capped_exit_positions = np.minimum(raw_exit_positions, week_last_pos_arr[entry_positions])
        capped_exit_positions = np.clip(capped_exit_positions, 0, n - 1)

        exits.iloc[np.unique(capped_exit_positions)] = True

    return entries, exits