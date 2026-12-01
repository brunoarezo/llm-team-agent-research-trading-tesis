import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (1, 3, "int"),   # dia de la semana de entrada: 1=martes, 2=miercoles, 3=jueves (pandas dayofweek, lunes=0)
    "dia_salida": (2, 4, "int"),    # dia de la semana de salida: 2=miercoles, 3=jueves, 4=viernes
    "hora_salida": (4, 20, "int"),  # hora minima (UTC de la serie) para el cierre en el dia de salida
    "n_ma": (5, 30, "int"),         # periodo de la media movil usada como filtro de no-desplome
    "hold_max": (6, 30, "int"),     # maximo de barras de 2h en cartera si no se alcanza el corte de salida
}


def indicators(df, dia_entrada, dia_salida, hora_salida, n_ma, hold_max):
    # dia_entrada, dia_salida, hora_salida y hold_max no generan series continuas propias
    # (son cortes de calendario), se declaran para respetar el contrato de firma comun.
    idx = pd.DatetimeIndex(df.index)

    sma_n = df["close"].rolling(window=n_ma, min_periods=n_ma).mean()
    dist_to_sma = df["close"] - sma_n

    weekday = pd.Series(idx.dayofweek, index=df.index).astype(float)
    hour = pd.Series(idx.hour, index=df.index).astype(float)

    return pd.DataFrame(
        {
            "sma_n": sma_n,
            "dist_to_sma": dist_to_sma,
            "weekday": weekday,
            "hour": hour,
        },
        index=df.index,
    )


def generate_signals(df, dia_entrada, dia_salida, hora_salida, n_ma, hold_max):
    ind = indicators(df, dia_entrada, dia_salida, hora_salida, n_ma, hold_max)

    idx = pd.DatetimeIndex(df.index)
    n = len(df)

    weekday = idx.dayofweek.to_numpy()
    hour = idx.hour.to_numpy()

    # dia natural de cada barra, para detectar la primera barra del dia (sin usar barras futuras)
    date_series = pd.Series(idx.normalize(), index=df.index)
    prev_date = date_series.shift(1)
    is_first_bar_of_day = (date_series != prev_date).to_numpy()

    close = df["close"]
    sma_n = ind["sma_n"]

    # filtro de no-desplome: cierre de la ULTIMA barra del dia anterior (= barra previa a la
    # primera barra del dia actual) por encima de su media movil, evaluado sobre barras cerradas.
    prev_close = close.shift(1).to_numpy()
    prev_sma = sma_n.shift(1).to_numpy()
    filtro_no_desplome = prev_close > prev_sma

    entry_candidate = (
        (weekday == dia_entrada) & is_first_bar_of_day & filtro_no_desplome
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            corte_alcanzado = (weekday[i] == dia_salida) and (hour[i] >= hora_salida)
            if corte_alcanzado or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits