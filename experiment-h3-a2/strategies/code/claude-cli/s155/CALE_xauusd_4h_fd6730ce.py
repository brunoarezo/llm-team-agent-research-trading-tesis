import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),        # dia ancla: 0=lunes ... 4=viernes
    "num_dias_entrada": (1, 2, "int"),   # 1 = solo dia_entrada, 2 = dia_entrada y el siguiente dia habil
    "filtro_n": (2, 12, "int"),          # barras cerradas usadas para el filtro de retorno negativo
    "hold_bars": (2, 18, "int"),         # barras de 4h que se mantiene la posicion
    "stop_atr": (0.5, 4.0, "float"),     # multiplo de ATR(20) para el stop de perdidas
}


def indicators(df, dia_entrada, num_dias_entrada, filtro_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de las ultimas filtro_n barras cerradas (solo pasado, causal)
    ret_filtro = close.pct_change(filtro_n)

    # ATR de 20 barras (True Range causal + media movil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Ultima barra de 4h del dia: para una rejilla fija de 6 barras/dia con
    # desfase r en [0,3], la ultima barra cae siempre en hora >= 20.
    # Se calcula solo con la hora de la barra actual, sin usar informacion futura.
    is_last_bar_of_day = (hour >= 20).astype(int)

    out = pd.DataFrame(
        {
            "ret_filtro": ret_filtro,
            "atr": atr,
            "dayofweek": dayofweek,
            "hour": hour,
            "is_last_bar_of_day": is_last_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, num_dias_entrada, filtro_n, hold_bars, stop_atr):
    ind = indicators(df, dia_entrada, num_dias_entrada, filtro_n, hold_bars, stop_atr)

    dia_base = int(dia_entrada) % 5
    entry_days = {dia_base}
    if int(num_dias_entrada) == 2:
        entry_days.add((dia_base + 1) % 5)

    day_ok = ind["dayofweek"].isin(entry_days)
    last_bar_ok = ind["is_last_bar_of_day"] == 1
    filter_ok = ind["ret_filtro"] < 0
    atr_ok = ind["atr"].notna()

    entry_signal_raw = (
        day_ok & last_bar_ok & filter_ok & ind["ret_filtro"].notna() & atr_ok
    ).to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    stop_level = -np.inf
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = low[i] <= stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = 0.0
                stop_level = -np.inf
                bars_held = 0
        else:
            if entry_signal_raw[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                stop_level = entry_price - stop_atr * atr[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits