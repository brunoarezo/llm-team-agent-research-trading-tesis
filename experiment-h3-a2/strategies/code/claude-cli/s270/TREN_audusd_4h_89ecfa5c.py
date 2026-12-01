import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (40, 80, "int"),
    "atr_corto": (5, 20, "int"),
    "atr_largo": (25, 60, "int"),
    "exp_mult": (0.9, 1.5, "float"),
    "stop_atr": (1.5, 4.0, "float"),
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
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, canal_n, atr_corto, atr_largo, exp_mult, stop_atr):
    close = df["close"]

    canal_salida_n = max(canal_n // 2, 1)

    canal_alto_entrada = close.shift(1).rolling(window=canal_n, min_periods=canal_n).max()
    canal_bajo_salida = close.shift(1).rolling(window=canal_salida_n, min_periods=canal_salida_n).min()

    atr_corto_s = _atr(df, atr_corto)
    atr_largo_s = _atr(df, atr_largo)
    umbral_expansion = atr_largo_s * exp_mult

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["atr_corto"] = atr_corto_s
    out["atr_largo"] = atr_largo_s
    out["umbral_expansion"] = umbral_expansion
    out["expansion_activa"] = atr_corto_s > umbral_expansion
    return out


def generate_signals(df, canal_n, atr_corto, atr_largo, exp_mult, stop_atr):
    close = df["close"]
    ind = indicators(df, canal_n, atr_corto, atr_largo, exp_mult, stop_atr)

    ruptura_alcista = close > ind["canal_alto_entrada"]
    expansion_ok = ind["expansion_activa"]

    entries = (ruptura_alcista & expansion_ok).fillna(False)

    ruptura_bajista = close < ind["canal_bajo_salida"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    atr_en_entrada = np.nan

    entries_vals = entries.values
    ruptura_bajista_vals = ruptura_bajista.fillna(False).values
    close_vals = close.values
    atr_corto_vals = ind["atr_corto"].values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            stop_price = precio_entrada - stop_atr * atr_en_entrada
            salida_canal = ruptura_bajista_vals[i]
            salida_stop = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)
            if salida_canal or salida_stop:
                exits_vals[i] = True
                en_posicion = False
                precio_entrada = np.nan
                atr_en_entrada = np.nan
                continue

        if (not en_posicion) and entries_vals[i]:
            en_posicion = True
            precio_entrada = close_vals[i]
            atr_en_entrada = atr_corto_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits