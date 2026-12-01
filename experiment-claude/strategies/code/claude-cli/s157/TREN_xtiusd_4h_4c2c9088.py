import pandas as pd

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_tendencia": (50, 300, "int"),
    "n_pendiente": (5, 60, "int"),
    "n_salida": (5, 30, "int"),
    "max_barras": (20, 200, "int"),
}


def indicators(df, n_entrada, n_tendencia, n_pendiente, n_salida, max_barras):
    close = df["close"]

    # Canal Donchian de entrada: máximo de los n_entrada cierres previos,
    # excluyendo la barra actual (shift(1) antes de la ventana rolling).
    donchian_high = close.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()

    # Canal Donchian de salida (asimétrico, más corto): mínimo de los
    # n_salida cierres previos, excluyendo la barra actual.
    donchian_low = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # Media móvil larga de tendencia y su valor n_pendiente barras atrás.
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    sma_tendencia_lag = sma_tendencia.shift(n_pendiente)
    pendiente = sma_tendencia - sma_tendencia_lag

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_tendencia"] = sma_tendencia
    out["sma_tendencia_lag"] = sma_tendencia_lag
    out["pendiente"] = pendiente
    # max_barras no genera un valor continuo propio: controla el criterio
    # de salida por tiempo aplicado sobre las señales en generate_signals.
    out["max_barras"] = max_barras
    return out


def generate_signals(df, n_entrada, n_tendencia, n_pendiente, n_salida, max_barras):
    ind = indicators(df, n_entrada, n_tendencia, n_pendiente, n_salida, max_barras)
    close = df["close"]

    entradas_crudas = (close > ind["donchian_high"]) & (ind["pendiente"] > 0)
    salida_canal = close < ind["donchian_low"]

    entradas_crudas = entradas_crudas.fillna(False).to_numpy()
    salida_canal = salida_canal.fillna(False).to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_operacion = 0

    for i in range(n):
        if not en_posicion:
            if entradas_crudas[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_operacion = 0
        else:
            barras_en_operacion += 1
            if salida_canal[i] or barras_en_operacion >= max_barras:
                exits.iloc[i] = True
                en_posicion = False

    return entries, exits