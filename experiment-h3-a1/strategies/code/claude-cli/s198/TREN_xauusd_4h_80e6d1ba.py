import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: continuación por ruptura de Donchian de 5 días (30 barras 4h)
# en XAUUSD, con filtro de actividad de tics (volumen de barra vs media de
# las últimas 20 barras) y salida por canal de Donchian corto o por tiempo
# máximo de permanencia.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    # Ancho del canal de Donchian de entrada, en barras 4h.
    # 30 barras ≈ 5 días de sesión (6 barras de 4h por día).
    "donchian_n": (10, 50, "int"),
    # Múltiplo de la media de volumen de tics de las últimas 20 barras
    # que debe superar la barra de ruptura para validar la entrada.
    "vol_mult": (0.6, 2.0, "float"),
    # Ancho del canal de Donchian de salida (más corto que el de entrada).
    "exit_n": (3, 17, "int"),
    # Número máximo de barras 4h que se mantiene la posición abierta.
    "hold_max": (10, 50, "int"),
}


def indicators(df, donchian_n, vol_mult, exit_n, hold_max):
    """
    Devuelve los valores continuos intermedios usados por la estrategia.
    Todos los cálculos usan exclusivamente información de barras ya
    cerradas (shift(1) antes de cualquier ventana móvil).
    """
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian de entrada: máximo de los `donchian_n` cierres
    # anteriores, excluyendo la barra en curso (shift(1) antes del rolling).
    donchian_high = close.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    # Canal de Donchian de salida (más corto): mínimo de los `exit_n`
    # cierres anteriores, excluyendo la barra en curso.
    exit_low = close.shift(1).rolling(exit_n, min_periods=exit_n).min()

    # Media de volumen de tics de las 20 barras previas (sin incluir la
    # barra actual) y ratio de la barra actual respecto a esa media.
    volume_ma20 = volume.shift(1).rolling(20, min_periods=20).mean()
    volume_ratio = volume / volume_ma20

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "exit_low": exit_low,
            "volume_ma20": volume_ma20,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, vol_mult, exit_n, hold_max):
    """
    Entrada: close > máximo de los `donchian_n` cierres previos Y
             volumen de la barra > vol_mult * media de volumen (20 barras previas).
    Salida:  close < mínimo de los `exit_n` cierres previos, o han
             transcurrido `hold_max` barras desde la entrada.
    Se evalúa barra a barra usando solo información pasada (sin lookahead)
    porque la salida por tiempo requiere llevar la cuenta de barras en
    posición, algo que no se puede vectorizar sin arrastrar estado.
    """
    ind = indicators(df, donchian_n, vol_mult, exit_n, hold_max)

    close = df["close"].to_numpy()
    donchian_high = ind["donchian_high"].to_numpy()
    exit_low = ind["exit_low"].to_numpy()
    volume_ratio = ind["volume_ratio"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1

            exit_channel_ok = (not np.isnan(exit_low[i])) and close[i] < exit_low[i]
            exit_time_ok = bars_in_position >= hold_max

            if exit_channel_ok or exit_time_ok:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            entry_channel_ok = (not np.isnan(donchian_high[i])) and close[i] > donchian_high[i]
            entry_volume_ok = (not np.isnan(volume_ratio[i])) and volume_ratio[i] > vol_mult

            if entry_channel_ok and entry_volume_ok:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits