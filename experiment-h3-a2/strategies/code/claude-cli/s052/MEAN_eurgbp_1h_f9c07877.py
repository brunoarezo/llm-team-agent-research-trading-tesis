import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ma_period": (20, 80, "int"),          # ventana de la media móvil y de la desviación de retornos
    "num_std": (1.0, 3.5, "float"),        # nº de desviaciones típicas para la banda inferior
    "session_start_hour": (0, 12, "int"),  # hora de inicio de sesión (hora del servidor)
    "session_end_hour": (12, 23, "int"),   # hora de fin de sesión (hora del servidor)
    "max_bars_hold": (5, 72, "int"),       # nº máximo de barras en posición
}


def indicators(df, ma_period, num_std, session_start_hour, session_end_hour, max_bars_hold):
    close = df["close"]

    # Media móvil de referencia (equilibrio del rango)
    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    # Desviación típica de los retornos de la ventana, expresada en precio
    returns = close.pct_change()
    ret_std = returns.rolling(ma_period, min_periods=ma_period).std()
    std_price = ret_std * ma

    # Banda inferior de sobreextensión
    lower_band = ma - num_std * std_price

    # Hora de la barra (hora del servidor, según el índice del propio dataframe)
    hour = pd.Series(df.index.hour, index=df.index)

    # Distancia del cierre a la banda, en desviaciones (para diagnóstico/uso continuo)
    dist_to_band_std = (close - lower_band) / std_price.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "ma": ma,
            "ret_std": ret_std,
            "std_price": std_price,
            "lower_band": lower_band,
            "hour": hour,
            "dist_to_band_std": dist_to_band_std,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_period, num_std, session_start_hour, session_end_hour, max_bars_hold):
    ind = indicators(df, ma_period, num_std, session_start_hour, session_end_hour, max_bars_hold)

    close = df["close"]
    open_ = df["open"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    hour = ind["hour"]

    # Condición de entrada: sobreextensión bajista + primer signo de agotamiento vendedor + sesión europea
    raw_entry = (
        (close < lower_band)
        & (close > open_)
        & (hour >= session_start_hour)
        & (hour <= session_end_hour)
        & lower_band.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ma_i = ma_vals[i]
            reverted_to_mean = (not np.isnan(ma_i)) and (close_vals[i] >= ma_i)
            time_out = bars_in_trade >= max_bars_hold

            if reverted_to_mean or time_out:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits