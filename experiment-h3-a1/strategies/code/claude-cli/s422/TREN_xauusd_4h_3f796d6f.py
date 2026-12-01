import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_canal": (10, 90, "int"),
    "comp_max": (0.5, 1.2, "float"),
    "ventana_salida": (5, 25, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, ventana_canal, comp_max, ventana_salida, stop_atr):
    close = df["close"]

    canal_max = close.shift(1).rolling(ventana_canal, min_periods=ventana_canal).max()
    canal_min_salida = close.shift(1).rolling(ventana_salida, min_periods=ventana_salida).min()

    rango_corto = _atr(df, ventana_canal)
    rango_largo = _atr(df, 4 * ventana_canal)

    sma_largo = close.rolling(4 * ventana_canal, min_periods=4 * ventana_canal).mean()

    compresion_prev = (rango_corto < comp_max * rango_largo).shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["rango_corto"] = rango_corto
    out["rango_largo"] = rango_largo
    out["sma_largo"] = sma_largo
    out["compresion_prev"] = compresion_prev.astype(float)
    out["stop_nivel"] = close - stop_atr * rango_corto
    return out


def generate_signals(df, ventana_canal, comp_max, ventana_salida, stop_atr):
    close = df["close"]
    ind = indicators(df, ventana_canal, comp_max, ventana_salida, stop_atr)

    compresion_prev = ind["compresion_prev"].fillna(0).astype(bool)
    ruptura = close > ind["canal_max"]
    estructura = close > ind["sma_largo"]

    valido = (
        ind["canal_max"].notna()
        & ind["rango_corto"].notna()
        & ind["rango_largo"].notna()
        & ind["sma_largo"].notna()
    )

    entries = compresion_prev & ruptura & estructura & valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    stop_nivel = np.nan

    canal_min_salida = ind["canal_min_salida"].values
    stop_calc = ind["stop_nivel"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
                stop_nivel = stop_calc[i]
        else:
            salida_trailing = (
                not np.isnan(canal_min_salida[i]) and close_vals[i] < canal_min_salida[i]
            )
            salida_stop = not np.isnan(stop_nivel) and close_vals[i] < stop_nivel

            if salida_trailing or salida_stop:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_nivel = np.nan

    return entries, exits