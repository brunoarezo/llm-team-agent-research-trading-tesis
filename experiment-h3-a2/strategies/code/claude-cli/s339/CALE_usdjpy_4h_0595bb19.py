import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (2, 4, "int"),
    "dias_activos": (1, 2, "int"),
}


def _hora_valida(hora_entrada):
    horas = [0, 4, 8, 12, 16, 20]
    return min(horas, key=lambda h: abs(h - hora_entrada))


def indicators(df, hora_entrada, ma_len, hold_bars, dias_activos):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = df.index.dayofweek
    hour = df.index.hour
    hora_objetivo = _hora_valida(hora_entrada)

    dias_permitidos = list(range(0, dias_activos))  # 0=lunes, 1=martes...

    es_dia_activo = pd.Series(np.isin(dow, dias_permitidos), index=df.index)
    es_hora_entrada = pd.Series(hour == hora_objetivo, index=df.index)

    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    estructura_alcista = close_prev > ma_prev

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_prev"] = close_prev
    out["ma_prev"] = ma_prev
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["es_dia_activo"] = es_dia_activo.astype(float)
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["hora_objetivo"] = hora_objetivo

    return out


def generate_signals(df, hora_entrada, ma_len, hold_bars, dias_activos):
    ind = indicators(df, hora_entrada, ma_len, hold_bars, dias_activos)

    condicion_entrada = (
        (ind["es_dia_activo"] == 1.0)
        & (ind["es_hora_entrada"] == 1.0)
        & (ind["estructura_alcista"] == 1.0)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = df.index.dayofweek
    fecha = df.index.normalize()

    ultima_entrada_dia = None
    en_posicion = False
    barras_restantes = 0

    idx = df.index
    cond_arr = condicion_entrada.values
    fecha_arr = fecha.values

    for i in range(len(idx)):
        if en_posicion:
            barras_restantes -= 1
            if barras_restantes <= 0:
                exits.iloc[i] = True
                en_posicion = False
            continue

        if cond_arr[i]:
            if ultima_entrada_dia is None or fecha_arr[i] != ultima_entrada_dia:
                entries.iloc[i] = True
                ultima_entrada_dia = fecha_arr[i]
                en_posicion = True
                barras_restantes = hold_bars

    return entries, exits