import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (3, 15, "int"),             # barras sobre las que se mide el retorno acumulado
    "k": (0.5, 3.0, "float"),        # multiplicador de desviaciones para el umbral de sobreventa
    "ma_window": (10, 60, "int"),    # ventana de la media móvil "media" (filtro de entrada y señal de salida)
    "vol_window": (20, 120, "int"),  # ventana larga sobre la que se mide la dispersión de los retornos de n barras
    "hold_max": (5, 40, "int"),      # barras máximas en posición antes de forzar la salida
}


def indicators(df, n, k, ma_window, vol_window, hold_max):
    close = df["close"]

    # Retorno acumulado de las últimas n barras (sin usar información futura:
    # compara el cierre actual contra el cierre de hace n barras).
    n_bar_return = close.pct_change(n)

    # Dispersión típica de ese retorno de n barras, medida sobre una ventana larga.
    rolling_std = n_bar_return.rolling(vol_window).std()

    # Media móvil de ventana media (filtro de régimen y disparador de salida).
    ma_medium = close.rolling(ma_window).mean()

    # Umbral inferior de sobreventa (continuo, sirve para auditar la señal).
    lower_threshold = -k * rolling_std

    out = pd.DataFrame(
        {
            "n_bar_return": n_bar_return,
            "rolling_std": rolling_std,
            "ma_medium": ma_medium,
            "lower_threshold": lower_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, ma_window, vol_window, hold_max):
    close = df["close"]

    n_bar_return = close.pct_change(n)
    rolling_std = n_bar_return.rolling(vol_window).std()
    ma_medium = close.rolling(ma_window).mean()
    lower_threshold = -k * rolling_std

    # --- Entrada: sobreventa de n barras frente a su propia dispersión,
    # confirmada por un cierre por debajo de la media móvil media.
    entries = (n_bar_return < lower_threshold) & (close < ma_medium)
    entries = entries.fillna(False)

    # --- Salida por cruce: el cierre pasa de estar por debajo a por encima
    # de la media móvil media (usa solo la barra actual y la anterior).
    cross_exit = (close > ma_medium) & (close.shift(1) <= ma_medium.shift(1))
    cross_exit = cross_exit.fillna(False)

    # --- Salida por tiempo máximo en la posición (hold_max barras desde la
    # entrada). Se simula de forma secuencial, usando solo datos ya conocidos
    # en cada barra, para poder contar barras transcurridas desde la entrada.
    entries_arr = entries.to_numpy()
    cross_arr = cross_exit.to_numpy()
    exits_arr = cross_arr.copy()

    in_position = False
    bars_since_entry = 0

    for i in range(len(close)):
        if in_position:
            bars_since_entry += 1
            if cross_arr[i]:
                in_position = False
                bars_since_entry = 0
            elif bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits