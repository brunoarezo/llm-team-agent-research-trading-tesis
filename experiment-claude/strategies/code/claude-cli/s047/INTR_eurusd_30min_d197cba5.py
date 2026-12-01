import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: continuación intradía en el solapamiento Londres-Nueva York
# (EURUSD, barras de 30min). Ventana horaria fija 13:00-17:00 UTC.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_break": (5, 30, "int"),      # nº de barras cerradas para el canal de ruptura
    "n_vol": (5, 40, "int"),        # nº de barras para la mediana de volumen
    "mult_v": (0.8, 3.0, "float"),  # multiplicador de volumen sobre la mediana
}

WINDOW_START_HOUR = 13.0  # 13:00 UTC
WINDOW_END_HOUR = 17.0    # 17:00 UTC
BAR_MINUTES = 30          # timeframe de la estrategia


def _hour_frac(df):
    idx = df.index
    return idx.hour + idx.minute / 60.0


def indicators(df, n_break, n_vol, mult_v):
    hour_frac = _hour_frac(df)

    in_window = (hour_frac >= WINDOW_START_HOUR) & (hour_frac < WINDOW_END_HOUR)
    # última barra que empieza dentro de la ventana (p.ej. 16:30 con barras de 30min)
    last_bar_of_window = in_window & ((hour_frac + BAR_MINUTES / 60.0) >= WINDOW_END_HOUR)

    # Canal de ruptura calculado SOLO con barras ya cerradas (shift(1) antes del rolling)
    prev_high = df["high"].shift(1).rolling(n_break, min_periods=n_break).max()
    prev_low = df["low"].shift(1).rolling(n_break, min_periods=n_break).min()

    # Filtro de actividad: mediana de volumen de barras ya cerradas
    vol_median = df["volume"].shift(1).rolling(n_vol, min_periods=n_vol).median()
    vol_threshold = vol_median * mult_v

    breakout_up = df["close"] - prev_high
    breakout_down = prev_low - df["close"]
    volume_ratio = df["volume"] / vol_median.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "in_window": in_window.astype(float),
            "last_bar_of_window": last_bar_of_window.astype(float),
            "prev_high": prev_high,
            "prev_low": prev_low,
            "vol_median": vol_median,
            "vol_threshold": vol_threshold,
            "breakout_up": breakout_up,
            "breakout_down": breakout_down,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_break, n_vol, mult_v):
    ind = indicators(df, n_break, n_vol, mult_v)

    in_window = ind["in_window"] > 0.5
    last_bar_of_window = ind["last_bar_of_window"] > 0.5

    breakout_condition = df["close"] > ind["prev_high"]
    volume_condition = df["volume"] > ind["vol_threshold"]

    entries = (in_window & breakout_condition & volume_condition).fillna(False)

    breakdown_condition = df["close"] < ind["prev_low"]
    exits = (last_bar_of_window | (in_window & breakdown_condition)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits