import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (5, 30, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "k_objetivo": (0.5, 4.0, "float"),
    "hold_max": (3, 30, "int"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, n_caida, k_sigma, k_objetivo, hold_max, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    returns = close.pct_change()

    # Retorno acumulado de las últimas n_caida barras
    cum_return_n = close / close.shift(n_caida) - 1.0

    # Desviación típica de ese retorno acumulado, estimada sobre 100 barras
    std_100 = cum_return_n.rolling(100).std()

    # Volatilidad realizada corta (20 barras) vs su mediana larga (200 barras)
    vol_20 = returns.rolling(20).std()
    vol_20_median_200 = vol_20.rolling(200).median()

    # ATR(14) clásico
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14).mean()

    umbral_caida = -k_sigma * std_100

    out = pd.DataFrame(
        {
            "cum_return_n": cum_return_n,
            "std_100": std_100,
            "umbral_caida": umbral_caida,
            "vol_20": vol_20,
            "vol_20_median_200": vol_20_median_200,
            "atr_14": atr_14,
            "close": close,
            "low": low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, k_sigma, k_objetivo, hold_max, k_stop):
    ind = indicators(df, n_caida, k_sigma, k_objetivo, hold_max, k_stop)

    cum_return_n = ind["cum_return_n"].to_numpy()
    umbral_caida = ind["umbral_caida"].to_numpy()
    vol_20 = ind["vol_20"].to_numpy()
    vol_20_median_200 = ind["vol_20_median_200"].to_numpy()
    atr_14 = ind["atr_14"].to_numpy()
    close = ind["close"].to_numpy()
    low = ind["low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_entry = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            cond_caida = cum_return_n[i] < umbral_caida[i]
            cond_vol_alta = vol_20[i] > vol_20_median_200[i]
            cond_no_cuchillo = close[i] > low[i]

            valid = (
                np.isfinite(cum_return_n[i])
                and np.isfinite(umbral_caida[i])
                and np.isfinite(vol_20[i])
                and np.isfinite(vol_20_median_200[i])
                and np.isfinite(atr_14[i])
            )

            if valid and cond_caida and cond_vol_alta and cond_no_cuchillo:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                atr_entry = atr_14[i]
                bars_held = 0
        else:
            bars_held += 1
            objetivo = entry_price + k_objetivo * atr_entry
            stop = entry_price - k_stop * atr_entry

            cond_objetivo = close[i] > objetivo
            cond_tiempo = bars_held >= hold_max
            cond_stop = close[i] < stop

            if cond_objetivo or cond_tiempo or cond_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                atr_entry = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits