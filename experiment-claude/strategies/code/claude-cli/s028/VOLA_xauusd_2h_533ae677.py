import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (40, 150, "int"),
    "umbral_bajo": (0.3, 0.8, "float"),
    "umbral_salida": (0.7, 1.5, "float"),
    "hold_bars": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_corto, n_largo, umbral_bajo, umbral_salida, hold_bars):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(window=n_largo, min_periods=n_largo).mean()

    ratio_vol = atr_corto / atr_largo

    # Mínimo de cierre de las últimas n_corto barras (incluye la barra actual,
    # ya cerrada; no usa información futura).
    roll_min_close = df["close"].rolling(window=n_corto, min_periods=n_corto).min()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_vol"] = ratio_vol
    out["roll_min_close"] = roll_min_close
    # Se exponen como columnas constantes para dejar trazabilidad del efecto
    # de cada parámetro sobre las condiciones de entrada/salida.
    out["umbral_bajo"] = umbral_bajo
    out["umbral_salida"] = umbral_salida
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, n_corto, n_largo, umbral_bajo, umbral_salida, hold_bars):
    ind = indicators(df, n_corto, n_largo, umbral_bajo, umbral_salida, hold_bars)

    ratio_vol = ind["ratio_vol"].to_numpy()
    roll_min_close = ind["roll_min_close"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        r = ratio_vol[i]
        m = roll_min_close[i]

        if np.isnan(r) or np.isnan(m):
            continue

        if in_position:
            bars_since_entry += 1
            if r > umbral_salida or bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            # Contracción extrema de volatilidad relativa Y el precio no está
            # en pleno deslizamiento a la baja (cierre por encima del mínimo
            # reciente).
            cond = (r < umbral_bajo) and (close[i] > m)
            if cond:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits