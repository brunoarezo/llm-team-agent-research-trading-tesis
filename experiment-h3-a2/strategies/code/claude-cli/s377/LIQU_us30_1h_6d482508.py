import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "sma_periodo": (50, 150, "int"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.5, 2.5, "float"),
}


def _atr(df, atr_periodo):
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
    return tr.rolling(atr_periodo, min_periods=atr_periodo).mean()


def indicators(df, atr_periodo, k_rango, sma_periodo, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_periodo)
    sma = close.rolling(sma_periodo, min_periods=sma_periodo).mean()

    bar_range = high - low
    rango_ratio = bar_range / atr

    rango_seguro = bar_range.replace(0, np.nan)
    close_pos_in_range = (close - low) / rango_seguro

    bajista = (close < open_).astype(float)
    tendencia_alcista = (close > sma).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "bar_range": bar_range,
            "rango_ratio": rango_ratio,
            "close_pos_in_range": close_pos_in_range,
            "bajista": bajista,
            "tendencia_alcista": tendencia_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_periodo, k_rango, sma_periodo, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, atr_periodo, k_rango, sma_periodo, hold_max, stop_atr)

    señal = (
        (close < open_)
        & (ind["rango_ratio"] > k_rango)
        & (ind["close_pos_in_range"] < 0.25)
        & (close > ind["sma"])
    )
    señal = señal.fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal.
    entries = señal.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada_idx = -1
    señal_high = np.nan
    señal_low = np.nan
    señal_atr = np.nan

    señal_high_arr = high.values
    señal_low_arr = low.values
    close_arr = close.values
    atr_arr = ind["atr"].values
    entries_arr = entries.values

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada_idx
            stop_nivel = señal_low - stop_atr * señal_atr

            salir = False
            if close_arr[i] > señal_high:
                salir = True
            elif barras_transcurridas >= hold_max:
                salir = True
            elif not np.isnan(stop_nivel) and close_arr[i] < stop_nivel:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False

        if entries_arr[i] and not en_posicion:
            # La barra de señal es la anterior a la entrada actual.
            idx_señal = i - 1
            if idx_señal >= 0:
                señal_high = señal_high_arr[idx_señal]
                señal_low = señal_low_arr[idx_señal]
                señal_atr = atr_arr[idx_señal]
                en_posicion = True
                barra_entrada_idx = i

    entries = entries & ~entries.shift(1).fillna(False) | entries  # mantiene forma original
    return entries, exits