import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "contraccion_pct": (0.05, 0.5, "float"),
    "n_tendencia": (20, 150, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 200, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _rolling_percentile_rank(series, window):
    # percentil (0-1) del valor actual dentro de su propia ventana de "window"
    # barras pasadas (incluida la propia barra), sin mirar al futuro.
    def _pct(x):
        current = x[-1]
        return (x <= current).sum() / len(x)

    min_periods = max(2, window // 5)
    return series.rolling(window, min_periods=min_periods).apply(_pct, raw=True)


def indicators(df, n_canal, contraccion_pct, n_tendencia, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr14 = tr.rolling(14, min_periods=14).mean()

    atr_percentile = _rolling_percentile_rank(atr14, 250)

    # Canal de Donchian superior para la entrada: máximo de las n_canal barras
    # PREVIAS a la actual (shift(1) excluye la barra en curso).
    donchian_upper_entrada = high.rolling(n_canal, min_periods=n_canal).max().shift(1)

    # Canal de Donchian inferior para el trailing stop de salida, también
    # calculado con barras previas a la actual.
    donchian_lower_salida = low.rolling(n_salida, min_periods=n_salida).min().shift(1)

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["atr_percentile"] = atr_percentile
    out["atr_percentile_prev"] = atr_percentile.shift(1)
    out["donchian_upper_entrada"] = donchian_upper_entrada
    out["donchian_lower_salida"] = donchian_lower_salida
    out["sma_tendencia"] = sma_tendencia
    out["hold_max_barras"] = hold_max
    return out


def generate_signals(df, n_canal, contraccion_pct, n_tendencia, n_salida, hold_max):
    ind = indicators(df, n_canal, contraccion_pct, n_tendencia, n_salida, hold_max)
    close = df["close"]

    ruptura = close > ind["donchian_upper_entrada"]
    contraccion_ok = ind["atr_percentile_prev"] <= contraccion_pct
    tendencia_ok = close > ind["sma_tendencia"]

    entrada_bruta = (ruptura & contraccion_ok & tendencia_ok).fillna(False).to_numpy()
    salida_trailing_bruta = (close < ind["donchian_lower_salida"]).fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entrada_bruta[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cierre_forzoso = barras_en_posicion >= hold_max
            if salida_trailing_bruta[i] or cierre_forzoso:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits