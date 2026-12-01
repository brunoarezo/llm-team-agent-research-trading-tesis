import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (100, 300, "int"),
    "n_caidas": (2, 5, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "k_stop": (1.5, 4.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n).mean()


def indicators(df, n_tend, n_caidas, k_atr, k_stop, hold_bars):
    close = df["close"]

    ma_tend = close.rolling(n_tend).mean().shift(1)
    ma_corta = close.rolling(20).mean().shift(1)
    atr14 = _atr(df, 14).shift(1)

    banda_inferior = ma_corta - k_atr * atr14

    caida = (close < close.shift(1)).astype(int)
    caidas_consecutivas = caida.groupby((caida != caida.shift()).cumsum()).cumsum()
    caidas_consecutivas = caidas_consecutivas.where(caida == 1, 0)

    tendencia_alcista = close > ma_tend

    out = pd.DataFrame(index=df.index)
    out["ma_tend"] = ma_tend
    out["ma_corta"] = ma_corta
    out["atr14"] = atr14
    out["banda_inferior"] = banda_inferior
    out["caidas_consecutivas"] = caidas_consecutivas
    out["tendencia_alcista"] = tendencia_alcista
    return out


def generate_signals(df, n_tend, n_caidas, k_atr, k_stop, hold_bars):
    close = df["close"]
    ind = indicators(df, n_tend, n_caidas, k_atr, k_stop, hold_bars)

    condicion_entrada = (
        ind["tendencia_alcista"]
        & (ind["caidas_consecutivas"] >= n_caidas)
        & (close < ind["banda_inferior"])
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = None
    atr_entrada = None
    barras_en_posicion = 0

    close_vals = close.values
    ma_corta_vals = ind["ma_corta"].values
    atr_vals = ind["atr14"].values
    cond_vals = condicion_entrada.values

    for i in range(n):
        if not en_posicion:
            if cond_vals[i] and not np.isnan(ma_corta_vals[i]) and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                atr_entrada = atr_vals[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida = False

            if not np.isnan(ma_corta_vals[i]) and close_vals[i] > ma_corta_vals[i]:
                salida = True

            if not salida and atr_entrada is not None and not np.isnan(atr_entrada):
                stop_price = precio_entrada - k_stop * atr_entrada
                if close_vals[i] < stop_price:
                    salida = True

            if not salida and barras_en_posicion >= hold_bars:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = None
                atr_entrada = None
                barras_en_posicion = 0

    return entries, exits