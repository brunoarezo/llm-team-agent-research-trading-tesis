import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "atr_n": (5, 30, "int"),
    "rango_max": (0.5, 2.0, "float"),
    "tendencia_n": (10, 60, "int"),
    "hold_bars": (3, 14, "int"),
}


def indicators(df, hora_cierre, atr_n, rango_max, tendencia_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # True range (usa solo el cierre previo, ya conocido)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR simple sobre las ultimas atr_n barras (ventana causal)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Mediana movil del propio ATR sobre las ultimas 60 barras (referencia de regimen)
    atr_median60 = atr.rolling(window=60, min_periods=60).median()

    # Umbral de rango contenido: por debajo de esto se considera jornada "tranquila"
    umbral_rango = atr_median60 * rango_max

    # Media movil de tendencia
    sma_trend = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    # Hora UTC en la que cierra la barra de 2h (se asume index = apertura de la barra)
    close_hour = (df.index.hour + 2) % 24
    close_hour = pd.Series(close_hour, index=df.index)

    # Nivel de corte de riesgo de hueco referenciado a la barra actual (informativo)
    stop_ref = low - 1.5 * atr

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_median60": atr_median60,
            "umbral_rango": umbral_rango,
            "sma_trend": sma_trend,
            "close_hour": close_hour,
            "stop_ref": stop_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, atr_n, rango_max, tendencia_n, hold_bars):
    ind = indicators(df, hora_cierre, atr_n, rango_max, tendencia_n, hold_bars)

    close = df["close"]
    low = df["low"]

    session_ok = ind["close_hour"] == hora_cierre
    range_ok = ind["atr"] < ind["umbral_rango"]
    trend_ok = close > ind["sma_trend"]
    datos_ok = ind["atr"].notna() & ind["atr_median60"].notna() & ind["sma_trend"].notna()

    signal_ok = (session_ok & range_ok & trend_ok & datos_ok).to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            stop_level = entry_low - 1.5 * entry_atr
            bars_held = i - entry_idx
            if low_vals[i] < stop_level or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
        else:
            if signal_ok[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits