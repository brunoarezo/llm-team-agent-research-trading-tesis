import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),      # ventana para detectar pico de volumen (tics)
    "k_ret": (0.5, 3.0, "float"),  # múltiplo de la desviación estándar del retorno de 2 barras
    "std_n": (50, 200, "int"),     # ventana para la desviación estándar de retornos de 2 barras
    "hold_max": (3, 20, "int"),    # barras máximas en posición antes de salir por tiempo
}


def indicators(df, vol_n, k_ret, std_n, hold_max):
    """
    Valores continuos intermedios de la estrategia:
    - ret2: retorno acumulado de las dos últimas barras cerradas (close[t]/close[t-2]-1)
    - ret2_std: desviación estándar móvil de ret2 sobre std_n barras
    - ret2_z: ret2 normalizado por ret2_std (magnitud de la liquidación)
    - vol_roll_max: máximo móvil de volumen sobre vol_n barras (incluye la barra actual)
    - target_level: close[t-2], nivel de recuperación usado para la salida
    Todo se calcula únicamente con información hasta la barra t (sin mirar al futuro).
    """
    close = df["close"]
    volume = df["volume"]

    ret2 = close / close.shift(2) - 1
    ret2_std = ret2.rolling(std_n, min_periods=std_n).std()
    ret2_z = ret2 / ret2_std.replace(0, np.nan)

    vol_roll_max = volume.rolling(vol_n, min_periods=vol_n).max()

    target_level = close.shift(2)

    return pd.DataFrame(
        {
            "ret2": ret2,
            "ret2_std": ret2_std,
            "ret2_z": ret2_z,
            "volume": volume,
            "vol_roll_max": vol_roll_max,
            "target_level": target_level,
        },
        index=df.index,
    )


def generate_signals(df, vol_n, k_ret, std_n, hold_max):
    """
    Entrada: dos cierres bajistas consecutivos (close[t]<close[t-1]<close[t-2]),
    volumen (proxy de actividad de tics) en el máximo de las últimas vol_n barras,
    y retorno acumulado de las dos barras por debajo de -k_ret desviaciones estándar
    de los retornos de 2 barras en las últimas std_n barras. La entrada se ejecuta
    en la apertura de la barra siguiente a la señal.

    Salida: se cierra cuando el cierre recupera el nivel previo a la liquidación
    (close > close[t-2] de la barra de señal) o cuando se cumplen hold_max barras
    en posición, lo que ocurra primero. Solo se admite una posición a la vez.
    """
    close = df["close"].values
    volume = df["volume"].values
    n = len(df)

    close_s = df["close"]
    volume_s = df["volume"]

    ret2 = close_s / close_s.shift(2) - 1
    ret2_std = ret2.rolling(std_n, min_periods=std_n).std()
    ret_condition = (ret2 < (-k_ret * ret2_std)).fillna(False).values

    vol_roll_max = volume_s.rolling(vol_n, min_periods=vol_n).max()
    vol_is_max = (volume_s >= vol_roll_max).fillna(False).values

    down1 = (close_s < close_s.shift(1)).fillna(False)
    down2 = (close_s.shift(1) < close_s.shift(2)).fillna(False)
    two_down = (down1 & down2).values

    signal = two_down & vol_is_max & ret_condition

    target_level = close_s.shift(2).values

    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    bars_held = 0
    target = None

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] > target or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
                target = None
                bars_held = 0
        else:
            if i > 0 and signal[i - 1] and not np.isnan(target_level[i - 1]):
                entries.iat[i] = True
                in_position = True
                target = target_level[i - 1]
                bars_held = 0

    return entries, exits