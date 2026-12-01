import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_previas": (2, 15, "int"),
    "ma_corto": (5, 30, "int"),
    "hold_bars": (1, 10, "int"),
}


def _barra_entrada_mask(df):
    """
    Marca la primera barra de 4h de cada miércoles cuya hora de apertura
    es >= 14 UTC (contiene o sigue inmediatamente a la publicación de
    inventarios de las 14:30 UTC). No depende de conocer la hora exacta
    de la rejilla de 4h: funciona para cualquier alineación (0/4/8/12/16/20,
    2/6/10/14/18/22, etc.). Es causal: solo usa el timestamp de la propia
    barra, nunca precios futuros.
    """
    idx = df.index
    is_wed = idx.weekday == 2
    is_after_1430 = idx.hour >= 14
    candidate = pd.Series(is_wed & is_after_1430, index=idx)

    dates = pd.Series(idx.date, index=idx)
    cum_en_dia = candidate.astype(int).groupby(dates).cumsum()

    return candidate & (cum_en_dia == 1)


def indicators(df, n_barras_previas, ma_corto, hold_bars):
    close = df["close"]
    high = df["high"]

    barra_entrada = _barra_entrada_mask(df)

    # Retorno acumulado de las n_barras_previas barras cerradas anteriores
    # a la publicación: compara el cierre de la barra previa con el cierre
    # n_barras_previas barras atrás. Usa solo barras < barra actual.
    prev_close = close.shift(1)
    ret_prev = prev_close / close.shift(1 + n_barras_previas) - 1.0

    # Media móvil corta evaluada con barras completamente cerradas antes
    # de la entrada (desplazada una barra).
    ma_close = close.rolling(ma_corto).mean()
    ma_shifted = ma_close.shift(1)

    # Máximo de las mismas n_barras_previas barras usadas en la condición
    # de entrada, para el criterio de salida anticipada por recuperación.
    level_max = high.rolling(n_barras_previas).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["barra_entrada"] = barra_entrada.astype(int)
    out["prev_close"] = prev_close
    out["ret_prev"] = ret_prev
    out["ma_shifted"] = ma_shifted
    out["level_max"] = level_max
    out["hold_bars_param"] = hold_bars  # expuesto para trazabilidad del contrato
    return out


def generate_signals(df, n_barras_previas, ma_corto, hold_bars):
    ind = indicators(df, n_barras_previas, ma_corto, hold_bars)

    barra_entrada = ind["barra_entrada"].astype(bool)
    ret_prev = ind["ret_prev"]
    prev_close = ind["prev_close"]
    ma_shifted = ind["ma_shifted"]
    level_max = ind["level_max"]

    entries = (
        barra_entrada
        & (ret_prev < 0)
        & (prev_close < ma_shifted)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    level_max_arr = level_max.to_numpy()
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        level = level_max_arr[pos]
        end = min(pos + hold_bars, n - 1)
        exit_pos = end  # salida por tiempo si no se recupera el máximo antes
        if not np.isnan(level):
            for j in range(pos + 1, end + 1):
                if high[j] >= level:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits