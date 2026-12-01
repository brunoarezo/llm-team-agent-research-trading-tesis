import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),   # hora (UTC, según índice) objetivo del cierre de la sesión americana
    "atr_n": (5, 30, "int"),          # ventana corta para el ATR (contracción de rango)
    "sma_n": (10, 100, "int"),        # ventana de la media móvil que define "no desapalancado"
    "hold_bars": (1, 12, "int"),      # barras de 2h que se mantiene la posición tras entrar
}


def indicators(df, hora_cierre, atr_n, sma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    # mediana móvil de ese ATR corto sobre las últimas 100 barras (sin usar el futuro)
    atr_median_100 = atr_avg.rolling(window=100, min_periods=20).median()

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # hora efectiva de cierre disponible en los datos, más cercana al parámetro pedido
    hours_present = np.unique(df.index.hour)
    dist = np.array(
        [min(abs(int(h) - hora_cierre), 24 - abs(int(h) - hora_cierre)) for h in hours_present]
    )
    target_hour = int(hours_present[np.argmin(dist)])
    is_close_bar = pd.Series(df.index.hour == target_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg"] = atr_avg
    out["atr_median_100"] = atr_median_100
    out["sma"] = sma
    out["close"] = close
    out["is_close_bar"] = is_close_bar.astype(int)
    return out


def generate_signals(df, hora_cierre, atr_n, sma_n, hold_bars):
    ind = indicators(df, hora_cierre, atr_n, sma_n, hold_bars)

    is_close_bar = ind["is_close_bar"] == 1
    contraction = ind["atr_avg"] < ind["atr_median_100"]
    carry_no_deleveraging = ind["close"] > ind["sma"]

    entries = is_close_bar & contraction & carry_no_deleveraging
    entries = entries.fillna(False)

    # salida hold_bars barras (de 2h) después de la entrada, sin condición discrecional
    exits = entries.shift(hold_bars, fill_value=False)

    return entries.astype(bool), exits.astype(bool)