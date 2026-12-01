import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "k_trend": (0.5, 4.0, "float"),
    "k_exit": (0.2, 3.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, n_vol, k_entry, k_trend, k_exit, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # Retorno de cada barra horaria (no usa nada futuro: compara close[t] con close[t-1]).
    ret = close.pct_change()

    # Volatilidad reciente propia del Brent: desviación típica de los retornos
    # horarios sobre una ventana móvil que termina en la barra actual.
    sigma = ret.rolling(window=n_vol, min_periods=n_vol).std()

    # Media móvil de tendencia: ventana más larga (múltiplo de n_vol) para
    # definir el régimen estructural sin añadir un parámetro libre extra.
    n_trend = n_vol * 3
    ma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    # Máximo de volumen de tics de la ventana reciente (incluye la barra
    # actual, ninguna información futura).
    vol_roll_max = volume.rolling(window=n_vol, min_periods=n_vol).max()

    # Variables continuas normalizadas, expuestas para poder auditar la lógica.
    ret_z = ret / sigma
    vol_ratio = volume / vol_roll_max
    dist_trend_z = (close / ma_trend - 1.0) / sigma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["ret_z"] = ret_z
    out["ma_trend"] = ma_trend
    out["dist_trend_z"] = dist_trend_z
    out["vol_roll_max"] = vol_roll_max
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_vol, k_entry, k_trend, k_exit, hold_bars):
    ind = indicators(df, n_vol, k_entry, k_trend, k_exit, hold_bars)

    sigma = ind["sigma"]
    ret_z = ind["ret_z"]
    vol_ratio = ind["vol_ratio"]
    dist_trend_z = ind["dist_trend_z"]

    # (a) caída horaria anómala respecto a la volatilidad reciente del Brent.
    cond_a = ret_z < -k_entry

    # (b) filtro de exclusión de información: la barra NO debe ser la de
    # mayor volumen de tics de la ventana (eso sería una barra de noticia,
    # movimiento permanente, no una liquidación mecánica).
    cond_b = vol_ratio < 1.0

    # (c) filtro de régimen: no comprar caídas dentro de un derrumbe
    # estructural (precio muy por debajo de su media de largo plazo).
    cond_c = dist_trend_z > -k_trend

    raw_signal = (cond_a & cond_b & cond_c & (sigma > 0)).fillna(False)

    # La condición se evalúa con la barra ya cerrada; la ejecución ocurre en
    # la apertura de la barra siguiente -> desplazamos 1 barra hacia delante
    # (nunca shift negativo, no hay adelanto de información).
    entry_candidate = raw_signal.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    sigma_arr = sigma.to_numpy()
    cand_arr = entry_candidate.to_numpy()

    # El stop siempre queda más lejos que el propio umbral de entrada, para
    # cortar el caso en el que la venta era información y no liquidación.
    k_stop = k_entry * 2.0

    in_pos = False
    entry_price = 0.0
    entry_sigma = 0.0
    bars_in_pos = 0

    for t in range(n):
        if in_pos:
            bars_in_pos += 1
            price_t = close_arr[t]
            tp_price = entry_price * (1.0 + k_exit * entry_sigma)
            sl_price = entry_price * (1.0 - k_stop * entry_sigma)

            if price_t >= tp_price or price_t <= sl_price or bars_in_pos >= hold_bars:
                exits.iloc[t] = True
                in_pos = False
                entry_price = 0.0
                entry_sigma = 0.0
                bars_in_pos = 0
        else:
            if cand_arr[t] and t > 0:
                prev_sigma = sigma_arr[t - 1]
                if not np.isnan(prev_sigma) and prev_sigma > 0:
                    entries.iloc[t] = True
                    in_pos = True
                    entry_price = open_arr[t]
                    entry_sigma = prev_sigma
                    bars_in_pos = 0

    return entries, exits