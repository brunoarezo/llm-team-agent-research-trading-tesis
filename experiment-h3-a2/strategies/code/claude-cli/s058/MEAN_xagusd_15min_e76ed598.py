import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (5, 30, "int"),          # barras para el retorno acumulado del pánico
    "a": (1.0, 4.0, "float"),     # múltiplo de desviación típica para el umbral de caída
    "N": (20, 100, "int"),        # ventana para desv. típica, volumen medio y SMA de salida
    "v": (1.2, 4.0, "float"),     # múltiplo de volumen de tics para detectar liquidación forzada
    "max_bars": (5, 60, "int"),   # barras máximas en posición
}


def indicators(df, p, a, N, v, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # retorno acumulado de las últimas p barras (usa solo información pasada/actual)
    ret_p = close.pct_change(p)

    # desviación típica de ese retorno, medida sobre una ventana móvil de N barras
    ret_std = ret_p.rolling(N).std()

    # volumen de tics medio móvil de N barras
    vol_ma = volume.rolling(N).mean()

    # posición del cierre dentro del rango de la propia barra (0 = mínimo, 1 = máximo)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    # media móvil de N barras, usada como referencia de recuperación para la salida
    sma_N = close.rolling(N).mean()

    out = pd.DataFrame(
        {
            "ret_p": ret_p,
            "ret_std": ret_std,
            "vol_ma": vol_ma,
            "close_pos": close_pos,
            "sma_N": sma_N,
        },
        index=df.index,
    )
    return out


def generate_signals(df, p, a, N, v, max_bars):
    ind = indicators(df, p, a, N, v, max_bars)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # (1) caída del retorno de p barras muy por debajo de su desviación típica habitual
    cond_panic = ind["ret_p"] < (-a * ind["ret_std"])
    # (2) pico de volumen de tics: huella de ejecución forzada
    cond_volume = volume > (v * ind["vol_ma"])
    # (3) cierre en el tercio superior del rango de la barra: la oferta forzada se agota
    cond_close_upper = ind["close_pos"] > (2.0 / 3.0)

    valid = ind["ret_p"].notna() & ind["ret_std"].notna() & ind["vol_ma"].notna() & ind["close_pos"].notna()

    entry_signal = cond_panic & cond_volume & cond_close_upper & valid

    # sin posiciones abiertas durante el fin de semana: se bloquean entradas cerca del
    # cierre del viernes y durante el fin de semana; también forzará el cierre de
    # cualquier posición abierta que llegue a esa ventana (más abajo)
    dow = df.index.dayofweek
    hour = df.index.hour
    weekend_block = pd.Series(
        ((dow == 4) & (hour >= 20)) | (dow == 5) | (dow == 6),
        index=df.index,
    )

    entry_signal = entry_signal & (~weekend_block)

    close_vals = close.values
    low_vals = low.values
    sma_vals = ind["sma_N"].values
    entry_sig_vals = entry_signal.values
    weekend_vals = weekend_block.values

    in_position = False
    entry_low = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            # recuperación de la media móvil de N barras
            if not np.isnan(sma_vals[i]) and close_vals[i] >= sma_vals[i]:
                exit_now = True
            # tiempo máximo en posición agotado
            elif bars_held >= max_bars:
                exit_now = True
            # invalidación: pierde el mínimo de la barra de entrada
            elif close_vals[i] < entry_low:
                exit_now = True
            # nunca mantener posiciones durante el fin de semana
            elif weekend_vals[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_low = None
                bars_held = 0
        else:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_low = low_vals[i]
                bars_held = 0

    return entries, exits