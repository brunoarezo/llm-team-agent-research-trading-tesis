import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),        # 0=lunes ... 4=viernes
    "ma_n": (10, 100, "int"),            # periodo SMA de tendencia larga (en barras 4h)
    "ret_prev_max": (-0.05, 0.05, "float"),  # techo del retorno de la semana previa cerrada
    "hold_bars": (1, 12, "int"),         # barras de 4h que se mantiene la posicion
    "stop_atr": (0.5, 4.0, "float"),     # multiplo de ATR(14) para el stop
}


def indicators(df, dia_entrada, ma_n, ret_prev_max, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia larga: SMA causal de ma_n barras de 4h
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # ATR(14) causal (Wilder simplificado con media movil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # Primera barra de cada dia (deteccion causal: compara con la fila anterior)
    day_id = pd.Series(df.index.date, index=df.index)
    is_first_of_day = (day_id != day_id.shift(1)).astype(int)
    # La primera fila del dataset no tiene referencia previa fiable: se marca como NaN de contexto
    is_first_of_day.iloc[0] = 1

    day_of_week = pd.Series(df.index.dayofweek, index=df.index)

    # Retorno de la semana previa YA CERRADA, alineado de forma causal
    weekly_close = close.resample("W").last()
    weekly_ret = weekly_close.pct_change()
    # Al re-indexar con ffill sobre el indice intradia, cada barra solo "ve" el
    # ultimo cierre semanal ya publicado (semana anterior), nunca el de su propia semana en curso.
    prev_week_return = weekly_ret.reindex(df.index, method="ffill")

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["prev_week_return"] = prev_week_return
    out["is_first_of_day"] = is_first_of_day
    out["day_of_week"] = day_of_week
    return out


def generate_signals(df, dia_entrada, ma_n, ret_prev_max, hold_bars, stop_atr):
    ind = indicators(df, dia_entrada, ma_n, ret_prev_max, hold_bars, stop_atr)

    close = df["close"].values
    low = df["low"].values
    sma = ind["sma"].values
    atr = ind["atr"].values
    prev_week_return = ind["prev_week_return"].values
    is_first_of_day = ind["is_first_of_day"].values
    day_of_week = ind["day_of_week"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_ok = (
        (is_first_of_day == 1)
        & (day_of_week == dia_entrada)
        & (close > sma)
        & (prev_week_return < ret_prev_max)
        & ~np.isnan(sma)
        & ~np.isnan(atr)
        & ~np.isnan(prev_week_return)
    )

    in_position = False
    entry_price = 0.0
    stop_price = -np.inf
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = low[i] <= stop_price
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False

        if (not in_position) and entry_ok[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            stop_price = entry_price - stop_atr * atr[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits