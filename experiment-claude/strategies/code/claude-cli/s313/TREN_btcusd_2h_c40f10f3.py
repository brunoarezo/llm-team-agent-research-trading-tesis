import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (20, 80, "int"),        # ventana de ruptura de canal (entrada)
    "vol_mult": (1.0, 2.5, "float"),   # multiplicador de participación de volumen
    "vol_n": (10, 50, "int"),          # ventana de la media de volumen
    "tendencia_n": (20, 100, "int"),   # ventana del filtro de pendiente / salida por media
    "salida_n": (10, 40, "int"),       # ventana del canal de salida (trailing)
}


def indicators(df, canal_n, vol_mult, vol_n, tendencia_n, salida_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Todo se referencia a la última barra CERRADA (t-1) respecto de la fila actual t.
    close_prev = close.shift(1)
    volume_prev = volume.shift(1)

    # Canal de ruptura: máximo de 'canal_n' barras terminando en t-2, es decir
    # SIN incluir la barra t-1 dentro de su propia ventana. Si se incluyera,
    # close[t-1] > max(... incluyendo high[t-1] ...) sería casi imposible
    # (close <= high de la misma barra) y la señal nunca dispararía.
    channel_high = high.shift(2).rolling(canal_n, min_periods=canal_n).max()

    # Media de volumen calculada hasta t-1 (incluida), para confirmar participación.
    vol_avg = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()

    # Media de tendencia (filtro de pendiente / salida) calculada hasta t-1.
    trend_avg = close.shift(1).rolling(tendencia_n, min_periods=tendencia_n).mean()

    # Canal de salida (trailing): mínimo de 'salida_n' barras terminando en t-2,
    # excluyendo t-1 por la misma razón que en la ruptura de entrada.
    channel_low = low.shift(2).rolling(salida_n, min_periods=salida_n).min()

    out = pd.DataFrame(
        {
            "close_prev": close_prev,
            "volume_prev": volume_prev,
            "channel_high": channel_high,
            "vol_avg": vol_avg,
            "vol_threshold": vol_mult * vol_avg,
            "trend_avg": trend_avg,
            "channel_low": channel_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_n, vol_mult, vol_n, tendencia_n, salida_n):
    ind = indicators(df, canal_n, vol_mult, vol_n, tendencia_n, salida_n)

    close_prev = ind["close_prev"]
    volume_prev = ind["volume_prev"]
    channel_high = ind["channel_high"]
    vol_threshold = ind["vol_threshold"]
    trend_avg = ind["trend_avg"]
    channel_low = ind["channel_low"]

    breakout = close_prev > channel_high
    participation = volume_prev > vol_threshold
    slope_filter = close_prev > trend_avg

    entries = breakout & participation & slope_filter
    entries = entries.fillna(False)

    trailing_exit = close_prev < channel_low
    trend_exit = close_prev < trend_avg

    exits = trailing_exit | trend_exit
    exits = exits.fillna(False)

    return entries, exits