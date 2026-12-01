import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_grupo": (0, 4, "int"),
    "hora_inicio": (6, 11, "int"),
    "ma_len": (20, 250, "int"),
    "hold_bars": (2, 12, "int"),
}

# Agrupaciones predefinidas de 2-3 dias de la semana (0=lunes ... 4=viernes)
_DIA_GRUPOS = {
    0: [0, 1],
    1: [1, 2],
    2: [2, 3],
    3: [3, 4],
    4: [0, 1, 2],
}


def _grupo_dias(dia_grupo):
    key = int(round(dia_grupo))
    if key not in _DIA_GRUPOS:
        key = max(0, min(4, key))
    return _DIA_GRUPOS[key]


def indicators(df, dia_grupo, hora_inicio, ma_len, hold_bars):
    close = df["close"]

    ma = close.rolling(window=int(ma_len), min_periods=int(ma_len)).mean()

    # Valores de la sesion previa ya cerrada (causal, sin mirar el futuro)
    prev_close = close.shift(1)
    prev_ma = ma.shift(1)

    dow = df.index.dayofweek
    hour = df.index.hour

    dias = _grupo_dias(dia_grupo)
    es_dia_grupo = pd.Series(np.isin(dow, dias), index=df.index)
    es_hora_inicio = pd.Series(hour == int(hora_inicio), index=df.index)

    regimen_no_bajista = (prev_close > prev_ma)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ma"] = ma
    out["prev_close"] = prev_close
    out["prev_ma"] = prev_ma
    out["regimen_no_bajista"] = regimen_no_bajista.astype(float)
    out["es_dia_grupo"] = es_dia_grupo.astype(float)
    out["es_hora_inicio"] = es_hora_inicio.astype(float)

    return out


def generate_signals(df, dia_grupo, hora_inicio, ma_len, hold_bars):
    ind = indicators(df, dia_grupo, hora_inicio, ma_len, hold_bars)

    es_dia_grupo = ind["es_dia_grupo"].astype(bool)
    es_hora_inicio = ind["es_hora_inicio"].astype(bool)
    regimen_no_bajista = ind["regimen_no_bajista"].astype(bool)
    ma_valida = ind["ma"].notna()

    entries = es_dia_grupo & es_hora_inicio & regimen_no_bajista & ma_valida
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    if entry_positions.size > 0:
        hold_bars_i = int(hold_bars)
        exit_positions = entry_positions + hold_bars_i

        valid = exit_positions < n
        entry_positions = entry_positions[valid]
        exit_positions = exit_positions[valid]

        # Solo cerrar dentro del mismo dia de calendario de la entrada
        fechas = df.index.normalize()
        mismo_dia = fechas[entry_positions] == fechas[exit_positions]
        exit_positions = exit_positions[mismo_dia]

        if exit_positions.size > 0:
            exits.iloc[exit_positions] = True

    return entries, exits