import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # periodo del ATR usado para normalizar el hueco y el stop
    "ma_n": (5, 60, "int"),         # periodo de la SMA de tendencia (filtro de régimen)
    "k_hueco": (0.1, 2.0, "float"), # umbral del hueco de apertura, en unidades de ATR
    "hold_bars": (1, 8, "int"),     # barras a mantener la posición tras la entrada (debe caber en la sesión)
    "stop_atr": (0.5, 4.0, "float"),# stop de protección, en unidades de ATR
}


def indicators(df, atr_n, ma_n, k_hueco, hold_bars, stop_atr):
    """
    Valores continuos intermedios:
      - atr: ATR (Wilder-simple) de atr_n periodos, solo con información pasada.
      - sma: media móvil de cierre de ma_n periodos (filtro de tendencia).
      - gap: hueco de apertura de la barra, normalizado por ATR
             = (open - close de la barra anterior) / ATR.
             Como los datos están ordenados en el tiempo, close.shift(1) en la
             primera barra del día es exactamente el cierre de la sesión previa,
             que es justo lo que pide la idea, sin necesidad de tratar el índice
             de fechas de forma especial (evita shiftear el DatetimeIndex).
      - first_of_day: 1.0 si la barra es la primera de una nueva jornada
             (su día calendario difiere del de la barra inmediatamente anterior),
             0.0 en caso contrario. Se calcula comparando la serie de días con
             su propio shift(1) hacia atrás -> nunca mira al futuro.
      - bar_range: close - open de la propia barra (fuerza de continuación intrabarra).
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)  # shift positivo sobre una Series -> no requiere freq

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    gap = (open_ - prev_close) / atr

    # día calendario de cada barra, como valores (no como índice), para poder
    # compararlo con su propio pasado sin tocar df.index directamente
    day = pd.Series(df.index.normalize(), index=df.index)
    prev_day = day.shift(1)
    first_of_day = (day != prev_day) & prev_day.notna()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["gap"] = gap
    out["first_of_day"] = first_of_day.astype(float)
    out["bar_range"] = close - open_
    return out


def generate_signals(df, atr_n, ma_n, k_hueco, hold_bars, stop_atr):
    """
    Entrada (solo largos), evaluada en la primera barra de cada sesión europea:
      - hueco alcista relevante: gap > k_hueco (en unidades de ATR)
      - la propia barra cierra por encima de su apertura (el flujo continúa)
      - close > SMA(ma_n): filtro de tendencia, evita comprar rebotes de
        cobertura dentro de una tendencia bajista dominante

    Salida:
      - transcurridas hold_bars barras desde la entrada, o
      - stop: close < close_entrada - stop_atr * ATR, o
      - cierre forzoso en cuanto empieza una nueva sesión y la posición
        sigue abierta (para no arrastrar el riesgo del hueco siguiente)

    Se usa un bucle secuencial (solo hacia adelante, con estado) porque el
    contrato exige señales sin look-ahead y, al mismo tiempo, una sola
    posición abierta a la vez con una duración de la operación (hold_bars)
    que depende de en qué barra ocurrió su propia entrada; expresarlo con
    shift/cumsum vectorizados puede confundir el cierre de una operación con
    la apertura casual de la siguiente en el mismo día de referencia. El
    bucle recorre el DataFrame en orden cronológico y en cada paso solo usa
    información ya conocida hasta esa barra.
    """
    ind = indicators(df, atr_n, ma_n, k_hueco, hold_bars, stop_atr)

    atr = ind["atr"].to_numpy()
    sma = ind["sma"].to_numpy()
    gap = ind["gap"].to_numpy()
    first_of_day = ind["first_of_day"].to_numpy() > 0.5

    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            stop_hit = (not np.isnan(atr[i])) and (
                close[i] < entry_close - stop_atr * atr[i]
            )
            time_hit = bars_in_trade >= hold_bars
            day_hit = first_of_day[i]

            if stop_hit or time_hit or day_hit:
                exits[i] = True
                in_position = False
                entry_close = np.nan
                bars_in_trade = 0

        if not in_position:
            cond = (
                first_of_day[i]
                and not np.isnan(gap[i])
                and gap[i] > k_hueco
                and close[i] > open_[i]
                and not np.isnan(sma[i])
                and close[i] > sma[i]
            )
            if cond:
                entries[i] = True
                in_position = True
                entry_close = close[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits