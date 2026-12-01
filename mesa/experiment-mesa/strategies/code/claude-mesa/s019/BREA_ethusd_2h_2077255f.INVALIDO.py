import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_nivel": (20, 110, "int"),
    "colchon": (0.03, 0.35, "float"),
    "ventana_sigma": (40, 260, "int"),
    "objetivo": (0.15, 2.6, "float"),
}


def _tenencia_max(ventana_nivel):
    return int(min(24, max(1, math.floor(ventana_nivel / 4))))


def indicators(df, ventana_nivel, colchon, ventana_sigma, objetivo):
    idx = df.index
    hours = idx.hour

    operable = pd.Series(hours != 0, index=idx)

    close_op = df["close"].where(operable)
    high_op = df["high"].where(operable)
    low_op = df["low"].where(operable)

    # N y S: extremos de las ventana_nivel barras operables ya cerradas
    # anteriores a la actual -> usar shift(1) antes de rolling.
    N = high_op.shift(1).rolling(window=ventana_nivel, min_periods=ventana_nivel).max()
    S = low_op.shift(1).rolling(window=ventana_nivel, min_periods=ventana_nivel).min()

    # retornos cierre a cierre sobre barras operables, usando close_op con
    # ffill solo para no romper el indice (no mira al futuro: cada valor usa
    # el ultimo cierre operable conocido hasta ese punto).
    close_op_ffill = close_op.ffill()
    ret_op = close_op_ffill.pct_change()
    sigma = ret_op.shift(1).rolling(window=ventana_sigma, min_periods=ventana_sigma).std()

    ancho = N - S
    umbral_entrada = N * (1 + colchon * sigma)

    close_prev = df["close"].shift(1)

    out = pd.DataFrame(index=idx)
    out["N"] = N
    out["S"] = S
    out["sigma"] = sigma
    out["ancho"] = ancho
    out["umbral_entrada"] = umbral_entrada
    out["close_prev"] = close_prev
    out["operable"] = operable
    out["hour"] = hours
    return out


def generate_signals(df, ventana_nivel, colchon, ventana_sigma, objetivo):
    idx = df.index
    ind = indicators(df, ventana_nivel, colchon, ventana_sigma, objetivo)

    hours = ind["hour"]
    operable = ind["operable"]
    N = ind["N"]
    S = ind["S"]
    ancho = ind["ancho"]
    umbral_entrada = ind["umbral_entrada"]
    close_prev = ind["close_prev"]

    close = df["close"]

    conquista_fresca = close_prev <= N
    condicion_entrada = (close > umbral_entrada) & conquista_fresca

    entradas = (
        operable
        & (hours != 22)
        & condicion_entrada
        & N.notna()
        & S.notna()
        & umbral_entrada.notna()
        & close_prev.notna()
    )
    entradas = entradas.fillna(False)
    entradas = pd.Series(entradas.to_numpy(), index=idx, dtype=bool)

    n = len(idx)
    entry_arr = entradas.to_numpy()
    operable_arr = operable.to_numpy()
    hours_arr = hours.to_numpy()
    ancho_arr = ancho.to_numpy()
    close_arr = close.to_numpy()

    tope = _tenencia_max(ventana_nivel)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    objetivo_precio = 0.0
    bars_held_operable = 0
    entry_i = -1

    for i in range(n):
        if in_position:
            if operable_arr[i]:
                bars_held_operable += 1

            hit_target = close_arr[i] >= objetivo_precio
            hit_time = bars_held_operable >= tope

            if hit_target or hit_time:
                # posponer si cae en barra hora 22 o 0
                if hours_arr[i] == 22 or hours_arr[i] == 0:
                    pass  # postergar al siguiente cierre operable
                else:
                    exits_arr[i] = True
                    in_position = False
                    entry_i = -1

        if (not in_position) and entry_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            w = ancho_arr[i]
            if not np.isfinite(w):
                w = 0.0
            objetivo_precio = entry_price + objetivo * w
            bars_held_operable = 0
            entry_i = i

    exits = pd.Series(exits_arr, index=idx, dtype=bool)

    return entradas, exits