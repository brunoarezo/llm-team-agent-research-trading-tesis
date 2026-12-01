import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# usdchf 2h - Prima de dislocacion del franco: compra tras desplome extremo
# con agotamiento de actividad (mean reversion, solo largo)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_bars": (3, 12, "int"),        # barras sobre las que se mide la caida acumulada
    "n_vol": (10, 40, "int"),        # ventana para std del retorno acumulado, media de volumen y SMA de salida
    "k_dev": (1.0, 3.5, "float"),    # multiplicador de desviacion estandar para el umbral de caida extrema
    "tercio_max": (0.15, 0.5, "float"),  # fraccion maxima de (close-low)/(high-low) admitida
    "hold_max": (5, 40, "int"),      # barras maximas en posicion
}


def indicators(df, n_bars, n_vol, k_dev, tercio_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas n_bars barras (solo info pasada: close actual vs close de hace n_bars)
    ret_cum = close / close.shift(n_bars) - 1.0

    # Desviacion estandar rodante de ese retorno acumulado, sobre n_vol observaciones
    std_cum = ret_cum.rolling(n_vol).std()

    # Umbral dinamico de caida extrema
    umbral_caida = -k_dev * std_cum

    # Media movil de volumen (n_vol barras) para detectar agotamiento
    vol_mean = volume.rolling(n_vol).mean()

    # Posicion del cierre dentro del rango de la barra (0 = minimo, 1 = maximo)
    rango = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rango

    # Media movil de cierre (n_vol barras) usada como nivel de recuperacion para salir
    sma_close = close.rolling(n_vol).mean()

    # Minimo de las n_bars barras (usado como stop de invalidacion tras una entrada)
    low_min_nbars = low.rolling(n_bars).min()

    out = pd.DataFrame(
        {
            "ret_cum": ret_cum,
            "std_cum": std_cum,
            "umbral_caida": umbral_caida,
            "vol_mean": vol_mean,
            "close_pos": close_pos,
            "sma_close": sma_close,
            "low_min_nbars": low_min_nbars,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bars, n_vol, k_dev, tercio_max, hold_max):
    ind = indicators(df, n_bars, n_vol, k_dev, tercio_max, hold_max)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # --- Condiciones de entrada, todas evaluadas con la barra ya cerrada ---
    cond_caida_extrema = ind["ret_cum"] <= ind["umbral_caida"]
    cond_agotamiento = volume <= ind["vol_mean"]
    cond_no_minimo = (ind["close_pos"] <= tercio_max) & (close > low)

    raw_signal = (cond_caida_extrema & cond_agotamiento & cond_no_minimo).fillna(False)

    n = len(df)
    close_v = close.to_numpy()
    sma_v = ind["sma_close"].to_numpy()
    stop_v = ind["low_min_nbars"].to_numpy()
    raw_v = raw_signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    stop_level = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            do_exit = False

            # Salida 1: el cierre recupera la media movil de n_vol barras
            if not np.isnan(sma_v[i]) and close_v[i] > sma_v[i]:
                do_exit = True
            # Salida 2: se cumple el tiempo maximo en posicion
            elif bars_in_pos >= hold_max:
                do_exit = True
            # Salida 3: el cierre pierde el minimo de las n_bars barras de la senal
            elif not np.isnan(stop_level) and close_v[i] < stop_level:
                do_exit = True

            if do_exit:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
                stop_level = np.nan
        else:
            if raw_v[i]:
                entries[i] = True
                in_pos = True
                bars_in_pos = 0
                stop_level = stop_v[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits