import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 10, "int"),
    "ventana": (2, 10, "int"),
    "caida_n": (2, 12, "int"),
    "umbral_atr": (0.1, 2.0, "float"),
    "hold_max": (4, 24, "int"),
}


def _atr(df, period=14):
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
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, hora_inicio, ventana, caida_n, umbral_atr, hold_max):
    close = df["close"]
    volume = df["volume"]

    atr = _atr(df, 14)

    # retorno acumulado (en unidades de precio) de las ultimas caida_n barras
    price_change_n = close - close.shift(caida_n)

    # umbral en las mismas unidades de precio que price_change_n
    threshold = -umbral_atr * atr

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    # mediana de volumen de las ultimas 100 ocurrencias de la misma hora del
    # dia, usando solo informacion estrictamente anterior (shift(1) dentro
    # de cada grupo horario, que ya esta ordenado cronologicamente)
    vol_median_by_hour = volume.groupby(hour_of_day).transform(
        lambda s: s.rolling(100, min_periods=20).median().shift(1)
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["price_change_n"] = price_change_n
    out["threshold"] = threshold
    out["hour"] = hour_of_day
    out["volume"] = volume
    out["vol_median_by_hour"] = vol_median_by_hour
    return out


def generate_signals(df, hora_inicio, ventana, caida_n, umbral_atr, hold_max):
    ind = indicators(df, hora_inicio, ventana, caida_n, umbral_atr, hold_max)

    hour = ind["hour"]
    hours_in_window = [(hora_inicio + i) % 24 for i in range(ventana)]
    in_asia_window = hour.isin(hours_in_window)

    caida_fuerte = ind["price_change_n"] < ind["threshold"]
    poco_volumen = ind["volume"] < ind["vol_median_by_hour"]

    datos_validos = ind["price_change_n"].notna() & ind["threshold"].notna() & ind["vol_median_by_hour"].notna()

    condicion_entrada = in_asia_window & caida_fuerte & poco_volumen & datos_validos

    # solo una entrada por dia: se queda con la primera ocurrencia True de
    # cada dia natural
    dias = pd.Series(df.index.date, index=df.index)
    contador_true_dia = condicion_entrada.astype(int).groupby(dias).cumsum()
    entries = condicion_entrada & (contador_true_dia == 1)

    hora_salida = 8  # apertura de Londres (UTC)
    n = len(df)
    hour_vals = hour.values
    entry_positions = np.flatnonzero(entries.values)

    exit_arr = np.zeros(n, dtype=bool)
    last = n - 1
    for idx in entry_positions:
        limite = min(idx + hold_max, last)
        salida = limite
        for j in range(idx + 1, limite + 1):
            if hour_vals[j] >= hora_salida:
                salida = j
                break
        exit_arr[salida] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits