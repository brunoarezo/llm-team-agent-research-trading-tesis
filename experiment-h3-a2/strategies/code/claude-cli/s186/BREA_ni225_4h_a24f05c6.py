import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 50, "int"),
    "c": (0.3, 1.5, "float"),
    "v": (0.5, 3.0, "float"),
    "m": (5, 40, "int"),
    "stop_atr": (1.0, 6.0, "float"),
}


def indicators(df, n, c, v, m, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de las n barras ANTERIORES a la actual (para el filtro de ruptura)
    prev_high_max = high.shift(1).rolling(n).max()

    # Mínimo de las m barras ANTERIORES a la actual (para el canal de salida)
    prev_low_min = low.shift(1).rolling(m).min()

    # Compresión del rango: desviación típica de retornos de las últimas n
    # barras frente a su mediana de las últimas 5n barras (todo causal, rolling)
    returns = close.pct_change()
    std_n = returns.rolling(n).std()
    median_std_5n = std_n.rolling(5 * n).median()

    # Volumen de tics de la barra frente a la media de las n barras ANTERIORES
    avg_vol_n = volume.shift(1).rolling(n).mean()

    # ATR de n barras (true range causal)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = tr.rolling(n).mean()

    out = pd.DataFrame(
        {
            "prev_high_max": prev_high_max,
            "prev_low_min": prev_low_min,
            "std_n": std_n,
            "median_std_5n": median_std_5n,
            "avg_vol_n": avg_vol_n,
            "atr_n": atr_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, c, v, m, stop_atr):
    ind = indicators(df, n, c, v, m, stop_atr)

    breakout = df["close"] > ind["prev_high_max"]
    compression = ind["std_n"] < (c * ind["median_std_5n"])
    vol_ok = df["volume"] > (v * ind["avg_vol_n"])

    raw_entry = (breakout & compression & vol_ok).fillna(False)
    channel_exit = (df["close"] < ind["prev_low_min"]).fillna(False)
    atr = ind["atr_n"]

    high = df["high"]
    close = df["close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak = -np.inf

    for i in range(len(df)):
        atr_i = atr.iloc[i]
        if in_position:
            hi_i = high.iloc[i]
            if hi_i > peak:
                peak = hi_i

            trailing_hit = False
            if not np.isnan(atr_i):
                trailing_hit = (peak - close.iloc[i]) >= (stop_atr * atr_i)

            if trailing_hit or bool(channel_exit.iloc[i]):
                exits.iloc[i] = True
                in_position = False
                peak = -np.inf
        else:
            if bool(raw_entry.iloc[i]) and not np.isnan(atr_i):
                entries.iloc[i] = True
                in_position = True
                peak = high.iloc[i]

    return entries, exits