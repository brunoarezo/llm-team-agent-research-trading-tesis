import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (2, 12, "int"),          # barras de la ventana de retorno acumulado
    "vol_lb": (10, 60, "int"),    # ventana para estimar la dispersión propia (sigma)
    "k": (0.5, 3.0, "float"),     # múltiplo de sigma que define la caída "anómala"
    "tp_mult": (0.3, 3.0, "float"),   # objetivo de salida en múltiplos de sigma de entrada
    "hold_bars": (2, 20, "int"),  # barras máximas en posición antes de salir por tiempo
}


def indicators(df, n, vol_lb, k, tp_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las últimas n barras (usa solo close_t y close_{t-n}, ambas cerradas)
    r_n = close / close.shift(n) - 1.0

    # Retorno de barra a barra, para medir la dispersión propia reciente
    bar_return = close.pct_change()

    # sigma_t: desviación típica de los retornos sobre vol_lb barras, conocida hasta t-1
    # (se desplaza una barra para no usar el retorno de la barra actual en su propia estimación)
    sigma_t = bar_return.rolling(vol_lb, min_periods=vol_lb).std().shift(1)

    # Umbral de caída anómala en unidades de sigma, escalado por sqrt(n)
    entry_threshold = -k * sigma_t * np.sqrt(n)

    # Posición del cierre dentro del rango de la barra (0 = en el low, 1 = en el high)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Nivel ilustrativo de take-profit si se entrase en la barra actual con la sigma vigente
    tp_level_illustrative = close * (1.0 + tp_mult * sigma_t)

    # Columna informativa constante para dejar trazado el horizonte máximo de holding
    hold_bars_col = pd.Series(float(hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "r_n": r_n,
            "bar_return": bar_return,
            "sigma_t": sigma_t,
            "entry_threshold": entry_threshold,
            "close_pos_in_range": close_pos_in_range,
            "tp_level_illustrative": tp_level_illustrative,
            "hold_bars": hold_bars_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, vol_lb, k, tp_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n, vol_lb, k, tp_mult, hold_bars)
    r_n = ind["r_n"]
    sigma_t = ind["sigma_t"]

    bar_range = high - low
    # Cierre en el cuartil inferior del rango de la barra (capitulación materializada)
    lower_quartile = close <= (low + 0.25 * bar_range)

    # Condición de caída anómala medida en unidades de dispersión propia
    fall_condition = r_n <= (-k * sigma_t * np.sqrt(n))

    raw_entry = (fall_condition & lower_quartile).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_sigma = np.nan
    bars_in_trade = 0

    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    sigma_vals = sigma_t.to_numpy()

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i] and np.isfinite(sigma_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_sigma = sigma_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            tp_price = entry_price * (1.0 + tp_mult * entry_sigma)
            if close_vals[i] >= tp_price or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_sigma = np.nan
                bars_in_trade = 0

    return entries, exits