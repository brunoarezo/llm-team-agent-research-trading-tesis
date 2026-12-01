import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Continuación de ruptura de máximos de N barras en XAUUSD 2h
# con filtro de estructura alcista previa (medias) y cierre en el extremo
# superior de la barra de ruptura.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_breakout": (10, 60, "int"),   # nº de barras del Donchian de entrada
    "ma_fast": (5, 40, "int"),       # media rápida (estructura alcista)
    "ma_slow": (20, 100, "int"),     # media lenta (estructura alcista)
    "exit_n": (3, 30, "int"),        # nº de barras del Donchian de salida
    "hold_max": (5, 60, "int"),      # nº máximo de barras en posición
}


def indicators(df, n_breakout, ma_fast, ma_slow, exit_n, hold_max):
    """Valores continuos intermedios usados para construir las señales."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las n_breakout barras ANTERIORES a la actual (excluye la
    # barra en curso mediante shift(1) antes del rolling).
    donchian_high_entry = (
        high.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()
    )

    # Mínimo de las exit_n barras anteriores, usado como gatillo de salida
    # (Donchian de salida, más corto que el de entrada).
    donchian_low_exit = (
        low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()
    )

    # Estructura de medias: alcista cuando ma_fast > ma_slow.
    ma_fast_s = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    ma_slow_s = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo,
    # 1 = máximo). Evita rupturas que se revierten dentro de la misma barra.
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
            "ma_fast": ma_fast_s,
            "ma_slow": ma_slow_s,
            "close_pos_in_range": close_pos_in_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_breakout, ma_fast, ma_slow, exit_n, hold_max):
    """Devuelve (entries, exits) como Series booleanas alineadas con df."""
    ind = indicators(df, n_breakout, ma_fast, ma_slow, exit_n, hold_max)
    close = df["close"]

    # Condición de entrada (evaluable barra a barra, sin datos futuros):
    #  - ruptura del máximo de N barras anteriores,
    #  - estructura alcista ya establecida (ma_fast > ma_slow),
    #  - cierre en el tercio superior del rango de la propia barra.
    raw_entry = (
        (close > ind["donchian_high_entry"])
        & (ind["ma_fast"] > ind["ma_slow"])
        & (ind["close_pos_in_range"] > 0.66)
    ).fillna(False)

    # Condición de salida por precio: ruptura del mínimo de exit_n barras.
    exit_price_cond = (close < ind["donchian_low_exit"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    # Recorrido secuencial: solo usa información hasta la barra actual
    # (raw_entry / exit_price_cond ya están construidas sin mirar al futuro).
    # Es necesario para poder aplicar la regla de "hold_max barras en
    # posición", que depende del estado (tiempo transcurrido desde la
    # entrada), algo que no se puede expresar con una condición puramente
    # vectorizada sobre una única barra.
    raw_entry_vals = raw_entry.to_numpy()
    exit_price_vals = exit_price_cond.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_price_vals[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits