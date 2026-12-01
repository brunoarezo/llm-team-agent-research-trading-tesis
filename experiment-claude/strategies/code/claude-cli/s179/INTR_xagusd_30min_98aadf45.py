import pandas as pd
import numpy as np

# Constantes fijas por la tesis (no son grados de libertad de optimización,
# son parte de la definición del patrón tal como está especificado):
LOOKBACK = 48          # media de rango/volumen sobre 48 barras de 30min (~24h)
ATR_PERIOD = 14        # atr(14) para objetivo/invalidación
CLOSE_POS_THRESH = 0.33  # cierre en el tercio inferior de la barra
SESSION_START_HOUR = 13  # ventana de liquidez americana [13,20] UTC
SESSION_END_HOUR = 20

PARAM_SPACE = {
    "k_rango": (1.0, 3.0, "float"),
    "k_tics": (1.0, 3.0, "float"),
    "m_atr": (0.5, 4.0, "float"),
    "s_atr": (0.5, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, k_rango, k_tics, m_atr, s_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    avg_range = rng.rolling(window=LOOKBACK, min_periods=LOOKBACK).mean()
    avg_volume = volume.rolling(window=LOOKBACK, min_periods=LOOKBACK).mean()

    prev_close = close.shift(1)
    close_pos = (close - low) / rng.replace(0, np.nan)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    in_session = ((hour >= SESSION_START_HOUR) & (hour <= SESSION_END_HOUR)).astype(float)

    range_ratio = rng / avg_range
    volume_ratio = volume / avg_volume

    capitulation_score = (
        (rng > k_rango * avg_range).astype(float)
        + (volume > k_tics * avg_volume).astype(float)
        + (close_pos < CLOSE_POS_THRESH).astype(float)
        + (close < prev_close).astype(float)
    )

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range": avg_range,
            "range_ratio": range_ratio,
            "volume": volume,
            "avg_volume": avg_volume,
            "volume_ratio": volume_ratio,
            "close_pos": close_pos,
            "atr": atr,
            "in_session": in_session,
            "capitulation_score": capitulation_score,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_rango, k_tics, m_atr, s_atr, hold_bars):
    ind = indicators(df, k_rango, k_tics, m_atr, s_atr, hold_bars)

    close = df["close"]
    prev_close = close.shift(1)

    rng = ind["range"]
    avg_range = ind["avg_range"]
    volume = ind["volume"]
    avg_volume = ind["avg_volume"]
    close_pos = ind["close_pos"]
    atr = ind["atr"]
    in_session = ind["in_session"] > 0.5

    # Barra de capitulación con expansión de tics dentro de la ventana americana.
    condition = (
        (rng > k_rango * avg_range)
        & (volume > k_tics * avg_volume)
        & (close_pos < CLOSE_POS_THRESH)
        & (close < prev_close)
        & in_session
    )
    condition = condition.fillna(False)

    # La señal se detecta con la barra t ya cerrada; se ejecuta en la apertura
    # de la barra siguiente (t+1), por eso se desplaza hacia adelante.
    entry_signal = condition.shift(1, fill_value=False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour.values
    close_values = close.values
    atr_values = atr.values
    entry_signal_values = entry_signal.values

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            atr_i = atr_values[i]
            if not np.isnan(atr_i) and not np.isnan(entry_price):
                if close_values[i] >= entry_price + m_atr * atr_i:
                    exit_now = True
                elif close_values[i] <= entry_price - s_atr * atr_i:
                    exit_now = True

            if bars_held >= hold_bars:
                exit_now = True

            # Salida forzada en la última barra de la ventana americana.
            if hours[i] == SESSION_END_HOUR:
                is_last_bar_of_data = i == n - 1
                next_hour_leaves_session = (
                    is_last_bar_of_data or hours[i + 1] != SESSION_END_HOUR
                )
                if next_hour_leaves_session:
                    exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
        else:
            if entry_signal_values[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_values[i]
                bars_held = 0

    return entries, exits