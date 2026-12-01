import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 20, "int"),
    "n_larga": (20, 80, "int"),
    "umbral_r": (1.0, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_corta, n_larga, umbral_r, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(window=n_corta, min_periods=n_corta).std()
    vol_larga = log_ret.rolling(window=n_larga, min_periods=n_larga).std()

    r = vol_corta / vol_larga

    media_close_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["r"] = r
    out["media_close_corta"] = media_close_corta
    return out


def generate_signals(df, n_corta, n_larga, umbral_r, hold_bars):
    ind = indicators(df, n_corta, n_larga, umbral_r, hold_bars)
    close = df["close"]
    r = ind["r"]

    # r cruzó por encima del umbral en la barra actual
    cruce_arriba = (r > umbral_r) & (r.shift(1) <= umbral_r)
    cruce_arriba = cruce_arriba.fillna(False)

    # ese cruce ocurrió en alguna de las últimas 3 barras (incluida la actual)
    cruce_reciente = (
        cruce_arriba.astype(int).rolling(window=3, min_periods=1).max().astype(bool)
    )

    # la expansión ya está girando a la baja
    r_bajando = r < r.shift(1)
    r_bajando = r_bajando.fillna(False)

    # se compra el lado deprimido de la expansión, no el eufórico
    cierre_bajo_media = close < ind["media_close_corta"]
    cierre_bajo_media = cierre_bajo_media.fillna(False)

    entries_raw = cruce_reciente & r_bajando & cierre_bajo_media

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    r_vals = r.to_numpy()
    raw_vals = entries_raw.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            r_now = r_vals[i]
            vol_normalizada = (not np.isnan(r_now)) and (r_now < 1.0)
            tiempo_agotado = bars_in_position >= hold_bars
            if vol_normalizada or tiempo_agotado:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits