import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (10, 35, "int"),
    "ma_lenta": (60, 150, "int"),
    "vent_estructura": (15, 50, "int"),
    "hold_max": (20, 60, "int"),
    "stop_atr": (0.8, 2.5, "float"),
}


def indicators(df, ma_rapida, ma_lenta, vent_estructura, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_r = close.rolling(ma_rapida).mean()
    ma_l = close.rolling(ma_lenta).mean()
    ma_l_prev20 = ma_l.shift(20)

    tendencia_alcista = (ma_r > ma_l) & (ma_l > ma_l_prev20)

    retroceso = (low <= ma_r) & (close > ma_r)

    min_estructura_prev = low.shift(1).rolling(vent_estructura).min()
    margen = 0.0025 * close
    estructura_intacta = close > (min_estructura_prev + margen)

    max_estructura_prev = high.shift(1).rolling(vent_estructura).max()

    prev_close = close.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_rapida"] = ma_r
    out["ma_lenta"] = ma_l
    out["ma_lenta_prev20"] = ma_l_prev20
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso"] = retroceso.astype(float)
    out["min_estructura_prev"] = min_estructura_prev
    out["estructura_intacta"] = estructura_intacta.astype(float)
    out["max_estructura_prev"] = max_estructura_prev
    out["atr14"] = atr14
    return out


def generate_signals(df, ma_rapida, ma_lenta, vent_estructura, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_rapida, ma_lenta, vent_estructura, hold_max, stop_atr)

    señal_entrada = (
        (ind["tendencia_alcista"] > 0)
        & (ind["retroceso"] > 0)
        & (ind["estructura_intacta"] > 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    objetivo_max = np.nan
    stop_nivel = np.nan

    ma_lenta_vals = ind["ma_lenta"].values
    atr_vals = ind["atr14"].values
    max_estructura_prev_vals = ind["max_estructura_prev"].values
    señal_vals = señal_entrada.values
    close_vals = close.values
    low_vals = low.values

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = False

            if not np.isnan(ma_lenta_vals[i]) and close_vals[i] < ma_lenta_vals[i]:
                salir = True

            if not np.isnan(objetivo_max) and close_vals[i] > objetivo_max:
                salir = True

            if barras_en_pos >= hold_max:
                salir = True

            if not np.isnan(stop_nivel) and close_vals[i] < stop_nivel:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                objetivo_max = np.nan
                stop_nivel = np.nan
            continue

        if i > 0 and señal_vals[i - 1] and not np.isnan(max_estructura_prev_vals[i - 1]):
            entries.iloc[i] = True
            en_posicion = True
            barras_en_pos = 0
            objetivo_max = max_estructura_prev_vals[i - 1]
            if not np.isnan(atr_vals[i]):
                stop_nivel = low_vals[i] - stop_atr * atr_vals[i]
            else:
                stop_nivel = np.nan

    return entries, exits