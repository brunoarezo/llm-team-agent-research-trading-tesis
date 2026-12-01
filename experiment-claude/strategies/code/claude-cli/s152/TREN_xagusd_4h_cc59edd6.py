import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (15, 80, "int"),   # longitud del canal de Donchian de entrada (ruptura)
    "n_ma": (10, 100, "int"),     # media móvil de filtro de tendencia mayor
    "n_salida": (10, 40, "int"),  # longitud del canal de Donchian de salida (trailing)
    "hold_max": (20, 200, "int"), # barras máximas en posición antes de salida forzosa
}


def indicators(df, n_canal, n_ma, n_salida, hold_max):
    # Canal superior de entrada: máximo de las n_canal barras ANTERIORES
    # (shift(1) excluye la barra actual, sin usar información futura).
    upper_channel = df["high"].rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    # Canal inferior de salida (trailing): mínimo de las n_salida barras ANTERIORES.
    lower_channel = df["low"].rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Media móvil de tendencia mayor, calculada solo con datos hasta la barra actual.
    sma_trend = df["close"].rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["sma_trend"] = sma_trend
    out["close"] = df["close"]
    # hold_max no genera una serie continua propia (es un contador de barras),
    # pero forma parte del contrato de parámetros y se usa en generate_signals.
    out["hold_max_param"] = float(hold_max)
    return out


def generate_signals(df, n_canal, n_ma, n_salida, hold_max):
    ind = indicators(df, n_canal, n_ma, n_salida, hold_max)

    close = df["close"]
    upper_channel = ind["upper_channel"]
    lower_channel = ind["lower_channel"]
    sma_trend = ind["sma_trend"]

    # Entrada: ruptura de máximos previos + filtro de tendencia mayor.
    entries = (close > upper_channel) & (close > sma_trend)
    entries = entries.fillna(False)

    # Salidas por trailing de Donchian o por pérdida de la media de tendencia.
    donchian_exit = (close < lower_channel).fillna(False)
    ma_exit = (close < sma_trend).fillna(False)

    # Salida forzosa tras hold_max barras desde la última entrada.
    # Cálculo vectorizado, solo con información pasada/actual (sin lookahead):
    # se propone hacia adelante el índice de la última entrada observada y se
    # mide cuántas barras han pasado desde entonces.
    n = len(df)
    bar_idx = np.arange(n)
    raw_entry_pos = np.where(entries.values, bar_idx, np.nan)
    last_entry_pos = pd.Series(raw_entry_pos, index=df.index).ffill()

    bars_since_entry = bar_idx - last_entry_pos.values
    hold_exit = pd.Series(bars_since_entry >= hold_max, index=df.index)
    hold_exit = hold_exit & last_entry_pos.notna()
    hold_exit = hold_exit.fillna(False)

    exits = donchian_exit | ma_exit | hold_exit
    exits = exits.fillna(False)

    return entries, exits