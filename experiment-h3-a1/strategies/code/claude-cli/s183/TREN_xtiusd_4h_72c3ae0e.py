import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_period": (30, 120, "int"),   # N: canal Donchian largo para la ruptura de entrada
    "exit_period": (5, 30, "int"),      # K: canal Donchian corto para la salida (K << N)
    "ma_period": (20, 100, "int"),      # M: filtro de tendencia (media móvil del cierre)
    "time_stop": (10, 60, "int"),       # H: stop temporal en barras desde la entrada
}


def indicators(df, entry_period, exit_period, ma_period, time_stop):
    """
    Valores continuos intermedios de la estrategia:
      - donchian_high: máximo de las últimas entry_period barras, EXCLUYENDO la barra actual
      - donchian_low: mínimo de las últimas exit_period barras, EXCLUYENDO la barra actual
      - ma: media móvil simple del cierre (filtro de tendencia)
      - bars_since_entry: número de barras transcurridas desde la última señal de entrada
    Todo se calcula con .shift(1)/rolling hacia atrás y ffill hacia adelante, sin usar
    información futura.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de entrada (largo): máximo de N barras previas, sin incluir la actual
    donchian_high = high.rolling(window=entry_period, min_periods=entry_period).max().shift(1)

    # Canal Donchian de salida (corto): mínimo de K barras previas, sin incluir la actual
    donchian_low = low.rolling(window=exit_period, min_periods=exit_period).min().shift(1)

    # Filtro de tendencia: media móvil del cierre
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    # Señal cruda de entrada (para medir barras desde la última entrada, sin lookahead)
    entry_raw = (close > donchian_high) & (close > ma)
    entry_raw = entry_raw.fillna(False)

    pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_pos = pos.where(entry_raw)
    entry_pos = entry_pos.ffill()  # propaga hacia adelante la última posición de entrada conocida
    bars_since_entry = pos - entry_pos

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["ma"] = ma
    out["bars_since_entry"] = bars_since_entry
    return out


def generate_signals(df, entry_period, exit_period, ma_period, time_stop):
    ind = indicators(df, entry_period, exit_period, ma_period, time_stop)
    close = df["close"]

    # Entrada: ruptura del canal Donchian largo + filtro de tendencia (cierre sobre la media)
    entries = (close > ind["donchian_high"]) & (close > ind["ma"])
    entries = entries.fillna(False)

    # Salida: ruptura del canal Donchian corto opuesto, o stop temporal de H barras
    price_exit = close < ind["donchian_low"]
    time_exit = ind["bars_since_entry"] >= time_stop

    exits = price_exit.fillna(False) | time_exit.fillna(False)

    return entries, exits