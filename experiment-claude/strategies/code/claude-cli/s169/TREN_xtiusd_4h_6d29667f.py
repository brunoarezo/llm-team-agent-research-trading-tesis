import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_momento": (20, 120, "int"),
    "n_tendencia": (20, 100, "int"),
    "n_pendiente": (5, 40, "int"),
    "k_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_momento, n_tendencia, n_pendiente, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_momento = int(n_momento)
    n_tendencia = int(n_tendencia)
    n_pendiente = int(n_pendiente)

    # Momento: retorno acumulado sobre n_momento barras cerradas
    momentum = close.pct_change(n_momento)

    # Media móvil de tendencia
    sma_tendencia = close.rolling(n_tendencia).mean()

    # Pendiente de la media: diferencia respecto a su valor n_pendiente barras atrás
    sma_pendiente = sma_tendencia - sma_tendencia.shift(n_pendiente)

    # ATR de n_tendencia barras (True Range clásico con cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["sma_tendencia"] = sma_tendencia
    out["sma_pendiente"] = sma_pendiente
    out["atr"] = atr
    return out


def generate_signals(df, n_momento, n_tendencia, n_pendiente, k_atr):
    close = df["close"]
    ind = indicators(df, n_momento, n_tendencia, n_pendiente, k_atr)

    momentum = ind["momentum"]
    sma_tendencia = ind["sma_tendencia"]
    sma_pendiente = ind["sma_pendiente"]
    atr = ind["atr"]

    cond_momentum = momentum > 0
    cond_encima_media = close > sma_tendencia
    cond_pendiente_pos = sma_pendiente > 0

    condicion_entrada = cond_momentum & cond_encima_media & cond_pendiente_pos
    condicion_entrada = condicion_entrada.fillna(False)

    cierre_bajo_media = (close < sma_tendencia).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    cond_entrada_vals = condicion_entrada.values
    cierre_bajo_media_vals = cierre_bajo_media.values

    en_posicion = False
    max_cierre_operacion = -np.inf

    for i in range(n):
        if not en_posicion:
            if cond_entrada_vals[i]:
                en_posicion = True
                max_cierre_operacion = close_vals[i]
                entries[i] = True
        else:
            # Actualizar máximo de cierre alcanzado desde la entrada (incluye la barra actual)
            if close_vals[i] > max_cierre_operacion:
                max_cierre_operacion = close_vals[i]

            atr_actual = atr_vals[i]
            retroceso_atr = (
                (max_cierre_operacion - close_vals[i]) >= k_atr * atr_actual
                if not np.isnan(atr_actual)
                else False
            )
            perder_media = cierre_bajo_media_vals[i]

            if retroceso_atr or perder_media:
                exits[i] = True
                en_posicion = False
                max_cierre_operacion = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits