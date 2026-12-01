import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (30, 120, "int"),
    "n_corta": (5, 20, "int"),
    "ret_max": (0.3, 2.0, "float"),
    "atr_periodo": (7, 30, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_larga, n_corta, ret_max, atr_periodo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_larga = close.rolling(n_larga).mean()
    media_corta = close.rolling(n_corta).mean()

    n_larga_half = max(int(n_larga // 2), 1)
    media_larga_prev = media_larga.shift(n_larga_half)

    estructura_alcista = (media_larga > media_larga_prev) & (close > media_larga)

    max_n_corta = close.rolling(n_corta).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    retroceso_atr = (max_n_corta - close) / atr.replace(0, np.nan)

    pullback_valido = (
        (close < media_corta)
        & (close > media_larga)
        & (retroceso_atr < ret_max)
        & (retroceso_atr >= 0)
    )

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_larga_prev"] = media_larga_prev
    out["media_corta"] = media_corta
    out["max_n_corta"] = max_n_corta
    out["atr"] = atr
    out["retroceso_atr"] = retroceso_atr
    out["estructura_alcista"] = estructura_alcista.astype(float)
    out["pullback_valido"] = pullback_valido.astype(float)

    return out


def generate_signals(df, n_larga, n_corta, ret_max, atr_periodo, hold_max):
    ind = indicators(df, n_larga, n_corta, ret_max, atr_periodo, hold_max)
    close = df["close"]

    estructura_alcista = ind["estructura_alcista"] > 0
    pullback_valido = ind["pullback_valido"] > 0
    media_larga = ind["media_larga"]
    max_n_corta_prev = ind["max_n_corta"].shift(1)

    en_condicion_entrada = estructura_alcista & pullback_valido
    en_condicion_entrada_prev = en_condicion_entrada.shift(1).fillna(False)

    rebote = close > close.shift(1)

    entries = (en_condicion_entrada_prev & rebote).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    max_ref = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    media_larga_arr = media_larga.to_numpy()
    max_n_corta_prev_arr = max_n_corta_prev.to_numpy()

    exits_list = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False

            if not np.isnan(max_ref) and close_arr[i] > max_ref:
                salir = True

            if not np.isnan(media_larga_arr[i]) and close_arr[i] < media_larga_arr[i]:
                salir = True

            if barras_en_posicion >= hold_max:
                salir = True

            if salir:
                exits_list[i] = True
                en_posicion = False
                max_ref = np.nan
                barras_en_posicion = 0

        if entries_arr[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0
            max_ref = max_n_corta_prev_arr[i]

    exits = pd.Series(exits_list, index=df.index)

    return entries, exits