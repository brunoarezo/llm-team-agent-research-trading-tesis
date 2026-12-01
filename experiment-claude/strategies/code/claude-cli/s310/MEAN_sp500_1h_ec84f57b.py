import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),        # ventana para la volatilidad horaria de referencia
    "n_trend": (20, 100, "int"),     # ventana de la media móvil de régimen
    "k_in": (0.5, 3.0, "float"),     # múltiplos de sigma para considerar el desplazamiento anómalo
    "hold_max": (1, 12, "int"),      # barras máximas en posición antes de salir por tiempo
}

# Hora (en la zona horaria del índice del DataFrame) de la barra de 1h que
# contiene el cierre de la sesión europea de Londres (16:30 hora de Londres
# cae dentro de la barra que abre a las 16:00). Se asume que el índice del
# DataFrame ya viene en esa referencia horaria (o UTC equivalente durante la
# sesión europea/americana solapadas). No es un parámetro libre: es un hecho
# de calendario, no algo que deba optimizarse.
LONDON_CLOSE_HOUR = 16


def indicators(df, n_vol, n_trend, k_in, hold_max):
    close = df["close"]
    open_ = df["open"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad horaria "propia" de la serie, usando solo información pasada
    # (excluye la barra actual del cálculo de su propia escala de referencia).
    vol = log_ret.shift(1).rolling(window=n_vol, min_periods=n_vol).std()

    trend_ma = close.rolling(window=n_trend, min_periods=n_trend).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_london_close_bar = (hour == LONDON_CLOSE_HOUR)

    # z-score del retorno de la barra de cierre europeo respecto a su propia
    # volatilidad reciente (solo tiene sentido interpretarlo en esas barras,
    # pero se calcula para toda la serie de forma continua).
    z = log_ret / vol.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "log_return": log_ret,
            "vol_ref": vol,
            "trend_ma": trend_ma,
            "z_score": z,
            "is_london_close_bar": is_london_close_bar.astype(float),
            "open": open_,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, n_trend, k_in, hold_max):
    ind = indicators(df, n_vol, n_trend, k_in, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    open_ = df["open"].values
    log_ret = ind["log_return"].values
    vol = ind["vol_ref"].values
    trend_ma = ind["trend_ma"].values
    is_london = ind["is_london_close_bar"].values

    in_position = False
    entry_idx = -1
    entry_open_level = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if (
                is_london[i] == 1.0
                and not math.isnan(vol[i])
                and vol[i] > 0
                and not math.isnan(trend_ma[i])
                and not math.isnan(log_ret[i])
            ):
                anomalous_drop = log_ret[i] < -k_in * vol[i]
                bull_regime = close[i] > trend_ma[i]
                if anomalous_drop and bull_regime:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_open_level = open_[i]
                    bars_held = 0
        else:
            bars_held += 1
            recovered = close[i] >= entry_open_level
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_open_level = np.nan
                bars_held = 0

    return entries, exits