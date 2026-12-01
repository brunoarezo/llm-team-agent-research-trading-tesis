import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
    "dia_inicio": (0, 4, "int"),
    "ventana_dias": (1, 3, "int"),
    "bar_entrada_dia": (0, 5, "int"),
}


def _entry_hour(df, bar_entrada_dia):
    # Deriva la hora de entrada a partir de las horas realmente presentes
    # en el índice (evita asumir 0/4/8/12/16/20 si la sesión del broker
    # está desplazada, que era la causa de que la señal nunca disparase).
    horas_presentes = sorted(pd.Index(df.index.hour).unique())
    if len(horas_presentes) == 0:
        return 0
    return horas_presentes[int(bar_entrada_dia) % len(horas_presentes)]


def indicators(df, ma_n, hold_bars, dia_inicio, ventana_dias, bar_entrada_dia):
    close = df["close"]
    sma = close.rolling(window=int(ma_n), min_periods=int(ma_n)).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    entry_hour = _entry_hour(df, bar_entrada_dia)
    dias_semana = set((int(dia_inicio) + i) % 5 for i in range(int(ventana_dias)))

    dia_ok = weekday.isin(dias_semana).astype(float)
    hora_ok = (hour == entry_hour).astype(float)
    dist_to_ma = close - sma

    out = pd.DataFrame(
        {
            "sma": sma,
            "weekday": weekday.astype(float),
            "hour": hour.astype(float),
            "dist_to_ma": dist_to_ma,
            "dia_ok": dia_ok,
            "hora_ok": hora_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, hold_bars, dia_inicio, ventana_dias, bar_entrada_dia):
    ind = indicators(df, ma_n, hold_bars, dia_inicio, ventana_dias, bar_entrada_dia)
    close = df["close"]
    sma = ind["sma"]

    entry_hour = _entry_hour(df, bar_entrada_dia)
    dias_semana = set((int(dia_inicio) + i) % 5 for i in range(int(ventana_dias)))

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    dia_hora_ok = weekday.isin(dias_semana) & (hour == entry_hour)
    debilidad_previa = close.shift(1) < sma.shift(1)

    entry_signal = (dia_hora_ok & debilidad_previa).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    hold_n = int(hold_bars)

    sma_vals = sma.to_numpy()
    close_vals = close.to_numpy()
    entry_vals = entry_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            sma_i = sma_vals[i]
            cruce_al_alza = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            if cruce_al_alza or bars_held >= hold_n:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits