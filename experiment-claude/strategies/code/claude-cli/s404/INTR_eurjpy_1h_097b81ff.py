import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 23, "int"),
    "ventana_horas": (1, 8, "int"),
    "dias_grupo": (0, 2, "int"),
    "ma_len": (20, 300, "int"),
}


def indicators(df, hora_inicio, ventana_horas, dias_grupo, ma_len):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    hour = df.index.hour
    dow = df.index.dayofweek  # 0=lunes ... 6=domingo

    # Ventana horaria con posible envoltura (wrap) sobre 24h
    hora_fin = (hora_inicio + ventana_horas) % 24
    if ventana_horas >= 24:
        in_window = pd.Series(True, index=df.index)
    elif hora_inicio < hora_fin:
        in_window = pd.Series((hour >= hora_inicio) & (hour < hora_fin), index=df.index)
    else:
        # la ventana cruza la medianoche
        in_window = pd.Series((hour >= hora_inicio) | (hour < hora_fin), index=df.index)

    # Grupo de días hábiles
    if dias_grupo == 0:
        dias_validos = [0, 1, 2, 3]       # lunes a jueves
    elif dias_grupo == 1:
        dias_validos = [1, 2, 3]          # martes a jueves
    else:
        dias_validos = [0, 1, 2, 3, 4]    # todos los días hábiles

    day_group = pd.Series(np.isin(dow, dias_validos), index=df.index)

    # Última hora de la ventana (barra de salida intradía)
    ultima_hora = (hora_inicio + ventana_horas - 1) % 24
    is_last_bar = pd.Series(hour == ultima_hora, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    out["prev_close_vs_prev_ma"] = close.shift(1) - ma.shift(1)
    out["in_window"] = in_window.astype(float)
    out["day_group"] = day_group.astype(float)
    out["is_last_bar_of_window"] = is_last_bar.astype(float)

    return out


def generate_signals(df, hora_inicio, ventana_horas, dias_grupo, ma_len):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    hour = df.index.hour
    dow = df.index.dayofweek

    hora_fin = (hora_inicio + ventana_horas) % 24
    if ventana_horas >= 24:
        in_window = pd.Series(True, index=df.index)
    elif hora_inicio < hora_fin:
        in_window = pd.Series((hour >= hora_inicio) & (hour < hora_fin), index=df.index)
    else:
        in_window = pd.Series((hour >= hora_inicio) | (hour < hora_fin), index=df.index)

    if dias_grupo == 0:
        dias_validos = [0, 1, 2, 3]
    elif dias_grupo == 1:
        dias_validos = [1, 2, 3]
    else:
        dias_validos = [0, 1, 2, 3, 4]

    day_group = pd.Series(np.isin(dow, dias_validos), index=df.index)

    ultima_hora = (hora_inicio + ventana_horas - 1) % 24
    is_last_bar_of_window = pd.Series(hour == ultima_hora, index=df.index)

    # Filtro: el cierre previo está por encima de la media móvil previa
    # (nada de información futura: usamos exclusivamente valores ya cerrados
    # antes de la barra actual)
    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    carry_filter = prev_close > prev_ma

    entries = in_window & day_group & carry_filter
    entries = entries.fillna(False)

    # Salida: fin de la franja horaria del día, o ruptura de la media móvil
    # con el cierre de la propia barra (decisión tomada al cierre de esa barra,
    # sin usar datos futuros)
    ma_break = close < ma
    exits = (in_window & is_last_bar_of_window) | ma_break
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits