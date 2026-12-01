import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (30, 80, "int"),
    "canal_salida": (10, 40, "int"),
    "atr_periodo": (7, 25, "int"),
    "atr_percentil": (10.0, 40.0, "float"),
    "atr_trailing_mult": (1.0, 3.5, "float"),
}


def indicators(df, canal_entrada, canal_salida, atr_periodo, atr_percentil, atr_trailing_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de ruptura (Donchian) de entrada, excluyendo la barra actual
    donchian_high_entrada = high.shift(1).rolling(canal_entrada).max()

    # Canal de salida más corto, excluyendo la barra actual
    donchian_low_salida = low.shift(1).rolling(canal_salida).min()

    # ATR(atr_periodo) clásico
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_periodo, adjust=False, min_periods=atr_periodo).mean()

    # Percentil móvil del ATR de las últimas 250 barras (usa solo datos pasados,
    # incluida la barra actual, ya que atr en t depende solo de datos hasta t)
    atr_umbral = atr.rolling(250, min_periods=50).quantile(atr_percentil / 100.0)

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entrada"] = donchian_high_entrada
    out["donchian_low_salida"] = donchian_low_salida
    out["atr"] = atr
    out["atr_umbral"] = atr_umbral
    out["atr_trailing_dist"] = atr * atr_trailing_mult
    return out


def generate_signals(df, canal_entrada, canal_salida, atr_periodo, atr_percentil, atr_trailing_mult):
    ind = indicators(df, canal_entrada, canal_salida, atr_periodo, atr_percentil, atr_trailing_mult)
    close = df["close"]

    ruptura_alcista = close > ind["donchian_high_entrada"]
    volatilidad_activa = ind["atr"] > ind["atr_umbral"]

    entries = (ruptura_alcista & volatilidad_activa).fillna(False)

    ruptura_bajista = close < ind["donchian_low_salida"]

    # Trailing stop por volatilidad: se calcula iterativamente el máximo
    # alcanzado desde la entrada, sin usar información futura.
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    trailing_dist_arr = ind["atr_trailing_dist"].to_numpy()
    salida_bajista_arr = ruptura_bajista.to_numpy()

    exits = np.zeros(n, dtype=bool)
    in_position = False
    max_desde_entrada = -np.inf

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            max_desde_entrada = close_arr[i]
            continue

        if in_position:
            max_desde_entrada = max(max_desde_entrada, close_arr[i])
            dist = trailing_dist_arr[i]
            trailing_stop_hit = (
                not np.isnan(dist)
                and close_arr[i] < (max_desde_entrada - dist)
            )
            salida_canal = bool(salida_bajista_arr[i])

            if trailing_stop_hit or salida_canal:
                exits[i] = True
                in_position = False
                max_desde_entrada = -np.inf

    exits = pd.Series(exits, index=df.index)

    return entries, exits