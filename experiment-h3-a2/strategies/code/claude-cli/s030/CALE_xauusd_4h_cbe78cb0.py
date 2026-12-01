import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_inicio": (0, 1, "int"),
    "n_ret": (3, 12, "int"),
    "k_ret": (0.5, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "n_tend": (10, 80, "int"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, dia_inicio, n_ret, k_ret, n_atr, n_tend, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    ret_acum = close / close.shift(n_ret) - 1.0

    umbral_retroceso = -k_ret * (atr / close)

    media_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    max_prev = high.shift(1).rolling(n_ret, min_periods=n_ret).max()

    dow = df.index.dayofweek
    dia1 = dia_inicio % 5
    dia2 = (dia_inicio + 1) % 5
    dia_en_set = pd.Series(
        np.isin(dow, [dia1, dia2]), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_acum"] = ret_acum
    out["umbral_retroceso"] = umbral_retroceso
    out["media_tend"] = media_tend
    out["max_prev_n_ret"] = max_prev
    out["dia_en_set"] = dia_en_set.astype(float)

    return out


def generate_signals(df, dia_inicio, n_ret, k_ret, n_atr, n_tend, hold_bars):
    ind = indicators(df, dia_inicio, n_ret, k_ret, n_atr, n_tend, hold_bars)
    close = df["close"]

    condicion_dia = ind["dia_en_set"] > 0.5
    condicion_retroceso = ind["ret_acum"] < ind["umbral_retroceso"]
    condicion_tendencia = close > ind["media_tend"]

    entries = condicion_dia & condicion_retroceso & condicion_tendencia
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    max_prev_arr = ind["max_prev_n_ret"].to_numpy()
    high_arr = df["high"].to_numpy()

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        nivel_objetivo = max_prev_arr[i]

        salida_idx = limite_tiempo

        if not np.isnan(nivel_objetivo):
            ventana_fin = min(i + hold_bars, n - 1)
            for j in range(i + 1, ventana_fin + 1):
                if high_arr[j] > nivel_objetivo:
                    salida_idx = j
                    break

        exits.iloc[salida_idx] = True

    return entries, exits