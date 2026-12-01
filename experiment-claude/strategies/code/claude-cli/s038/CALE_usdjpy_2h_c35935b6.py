import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (20, 120, "int"),        # barras de 2h para el ATR (rango verdadero medio)
    "q": (0.1, 1.0, "float"),     # umbral de debilidad asiática, en multiplos del ATR
    "p": (0.3, 1.7, "float"),     # objetivo de recorrido favorable, en multiplos del ATR
    "stop_mult": (0.5, 2.5, "float"),  # stop de proteccion, en multiplos del ATR
}

# Estructura horaria de la sesion (fija, no es un parametro libre: viene dada
# por la idea, que fija los horarios de entrada/salida en terminos de sesiones).
# Con barras de 2h y un dia de trading que arranca en la apertura de Tokio:
#   barra 0: apertura de Tokio
#   barra 3: cierre de la 4a barra de 2h -> aprox. 08:00 CET, fin de sesion Tokio
#   barra 3+4=7: aprox. apertura de Nueva York
_ENTRY_BAR_OF_DAY = 3
_EXIT_OFFSET = 4


def indicators(df, N, q, p, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=N, min_periods=N).mean()

    day_key = df.index.normalize()
    grp = df.groupby(day_key)
    bar_of_day = grp.cumcount()
    day_open = grp["open"].transform("first")
    day_ret = close - day_open  # retorno acumulado desde apertura de Tokio, en yenes
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "bar_of_day": bar_of_day.astype(float),
            "weekday": weekday.astype(float),
            "day_open": day_open,
            "day_ret": day_ret,
            "entry_threshold": -q * atr,
            "tp_threshold": p * atr,
            "sl_threshold": -stop_mult * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, q, p, stop_mult):
    ind = indicators(df, N, q, p, stop_mult)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_of_day = ind["bar_of_day"]
    weekday = ind["weekday"]
    day_ret = ind["day_ret"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Candidatos: lunes/martes, en la barra que cierra la sesion de Tokio,
    # con el retorno acumulado del dia por debajo de -q * ATR.
    is_candidate = (
        (bar_of_day == _ENTRY_BAR_OF_DAY)
        & weekday.isin([0, 1])
        & atr.notna()
        & (day_ret < -q * atr)
    )

    candidate_positions = np.flatnonzero(is_candidate.values)

    for i in candidate_positions:
        if i >= n - 1:
            continue  # no queda barra futura donde poder salir

        atr_i = atr.iloc[i]
        if pd.isna(atr_i) or atr_i <= 0:
            continue

        entry_price = close.iloc[i]
        tp_level = entry_price + p * atr_i
        sl_level = entry_price - stop_mult * atr_i

        target_j = min(i + _EXIT_OFFSET, n - 1)
        exit_j = target_j

        for j in range(i + 1, target_j + 1):
            hi = high.iloc[j]
            lo = low.iloc[j]
            if hi >= tp_level or lo <= sl_level:
                exit_j = j
                break

        entries.iloc[i] = True
        exits.iloc[exit_j] = True

    return entries, exits