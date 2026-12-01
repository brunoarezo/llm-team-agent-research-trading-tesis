import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 50, "int"),
    "pct_umbral": (0.10, 0.35, "float"),
    "k_sigma": (0.5, 3.0, "float"),
    "n_ma": (8, 32, "int"),
    "hold_bars": (5, 30, "int"),
}


def indicators(df, n_rango, pct_umbral, k_sigma, n_ma, hold_bars):
    close = df["close"]

    # Percentil móvil del cierre (dislocación por debajo de la cola de la distribución reciente)
    rolling_quantile = close.rolling(n_rango, min_periods=n_rango).quantile(pct_umbral)

    # Retorno acumulado de las últimas 3 barras y su magnitud relativa a la volatilidad de 2h reciente
    cum_ret_3 = close / close.shift(3) - 1.0
    ret_1 = close.pct_change()
    std_50 = ret_1.rolling(50, min_periods=50).std()
    umbral_dislocacion = k_sigma * std_50

    # Media móvil de salida por recuperación
    ma_n = close.rolling(n_ma, min_periods=n_ma).mean()

    # Marca de primera barra de la sesión (barra que absorbe el hueco de apertura importado)
    dates = pd.Series(df.index.date, index=df.index)
    is_new_session = dates != dates.shift(1)
    is_new_session.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["rolling_quantile"] = rolling_quantile
    out["cum_ret_3"] = cum_ret_3
    out["std_50"] = std_50
    out["umbral_dislocacion"] = umbral_dislocacion
    out["ma_n"] = ma_n
    out["is_new_session"] = is_new_session.astype(bool)
    return out


def generate_signals(df, n_rango, pct_umbral, k_sigma, n_ma, hold_bars):
    close = df["close"]
    ind = indicators(df, n_rango, pct_umbral, k_sigma, n_ma, hold_bars)

    # Condiciones evaluadas sobre la barra ya cerrada
    cond_percentil = close < ind["rolling_quantile"]
    cond_caida = (ind["cum_ret_3"] < 0.0) & (ind["cum_ret_3"].abs() > ind["umbral_dislocacion"])
    cond_sesion = ~ind["is_new_session"]  # excluye la barra que absorbe el gap de apertura

    # Se materializan con shift(1) antes de combinarse: la señal usa solo información
    # de la barra previa ya cerrada, nunca la barra en curso.
    cond_percentil = cond_percentil.shift(1).fillna(False)
    cond_caida = cond_caida.shift(1).fillna(False)
    cond_sesion = cond_sesion.shift(1).fillna(False)

    entries_raw = (cond_percentil & cond_caida & cond_sesion).fillna(False)

    # Cruce alcista del cierre sobre la media móvil de salida
    cruce_ma = (close > ind["ma_n"]) & (close.shift(1) <= ind["ma_n"].shift(1))
    cruce_ma = cruce_ma.fillna(False)

    n = len(df)
    entries_arr = entries_raw.to_numpy()
    cruce_arr = cruce_ma.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if cruce_arr[i] or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits