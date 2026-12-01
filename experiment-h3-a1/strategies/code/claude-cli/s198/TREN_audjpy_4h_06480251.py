import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_salida": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "umbral_contraccion": (0.5, 1.2, "float"),
    "k_stop": (1.5, 5.0, "float"),
}


def indicators(df, n_canal, n_salida, n_atr, umbral_contraccion, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_median = atr.rolling(4 * n_atr, min_periods=4 * n_atr).median()
    umbral_atr = atr_median * umbral_contraccion

    donchian_upper = high.rolling(n_canal, min_periods=n_canal).max().shift(1)
    donchian_lower_exit = low.rolling(n_salida, min_periods=n_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_median": atr_median,
            "umbral_atr": umbral_atr,
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_salida, n_atr, umbral_contraccion, k_stop):
    ind = indicators(df, n_canal, n_salida, n_atr, umbral_contraccion, k_stop)

    close = df["close"]
    high = df["high"]

    breakout = close > ind["donchian_upper"]
    contraido = ind["atr"] < ind["umbral_atr"]
    señal_entrada = (
        breakout
        & contraido
        & ind["donchian_upper"].notna()
        & ind["umbral_atr"].notna()
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.values
    high_v = high.values
    atr_v = ind["atr"].values
    lower_exit_v = ind["donchian_lower_exit"].values
    señal_v = señal_entrada.values

    en_posicion = False
    max_desde_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if señal_v[i]:
                entries.iloc[i] = True
                en_posicion = True
                max_desde_entrada = high_v[i]
        else:
            if high_v[i] > max_desde_entrada:
                max_desde_entrada = high_v[i]

            cond_canal = (not np.isnan(lower_exit_v[i])) and close_v[i] < lower_exit_v[i]

            if not np.isnan(atr_v[i]):
                nivel_stop = max_desde_entrada - k_stop * atr_v[i]
                cond_stop = close_v[i] < nivel_stop
            else:
                cond_stop = False

            if cond_canal or cond_stop:
                exits.iloc[i] = True
                en_posicion = False
                max_desde_entrada = np.nan

    return entries, exits