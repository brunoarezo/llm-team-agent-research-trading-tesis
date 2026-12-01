import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_don": (10, 60, "int"),
    "n_comp": (10, 60, "int"),
    "p_comp": (20.0, 70.0, "float"),
    "v_mult": (1.0, 3.0, "float"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, n_don, n_comp, p_comp, v_mult, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n_don = int(n_don)
    n_comp = int(n_comp)

    # Rango (proxy de amplitud/actividad) barra a barra
    bar_range = high - low

    # Rango medio de compresión de las últimas n_comp barras (excluyendo la actual)
    comp_range_mean = bar_range.shift(1).rolling(n_comp, min_periods=n_comp).mean()

    # Percentil p del rango de las últimas 200 barras (excluyendo la actual, solo pasado)
    def _pct_rank_last(x):
        # x son valores pasados (shift(1) ya aplicado); calculamos en qué percentil
        # cae el rango medio de compresión respecto a la distribución de rangos previos.
        return np.nanpercentile(x, p_comp)

    range_percentile_200 = bar_range.shift(1).rolling(200, min_periods=100).apply(
        lambda x: np.nanpercentile(x, p_comp), raw=True
    )

    # Umbral de compresión: el rango medio reciente debe estar por debajo del percentil p
    is_compressed = comp_range_mean < range_percentile_200

    # Donchian: máximo y mínimo de las últimas n_don barras EXCLUYENDO la barra actual
    donchian_high = high.shift(1).rolling(n_don, min_periods=n_don).max()
    donchian_low = low.shift(1).rolling(n_don, min_periods=n_don).min()

    # Volumen (tics) de la barra vs su media de n_comp barras previas (excluyendo la actual)
    vol_mean_comp = volume.shift(1).rolling(n_comp, min_periods=n_comp).mean()
    vol_ratio = volume / vol_mean_comp

    # ATR (Wilder simplificado) para el trailing stop
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_comp, min_periods=n_comp).mean()

    # Máximo alcanzado desde ahora hacia atrás (para referencia visual del trailing,
    # se recalcula de forma expansiva en generate_signals sobre la posición abierta;
    # aquí exponemos solo el ATR y el trailing "estático" basado en el máximo móvil
    # de las últimas n_don barras, sin mirar al futuro).
    rolling_max_close_ref = close.rolling(n_don, min_periods=1).max()
    trailing_stop_ref = rolling_max_close_ref - atr_mult * atr

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "comp_range_mean": comp_range_mean,
            "range_percentile_200": range_percentile_200,
            "is_compressed": is_compressed.astype(float),
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "vol_mean_comp": vol_mean_comp,
            "vol_ratio": vol_ratio,
            "atr": atr,
            "trailing_stop_ref": trailing_stop_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_don, n_comp, p_comp, v_mult, atr_mult):
    n_don = int(n_don)
    n_comp = int(n_comp)

    ind = indicators(df, n_don, n_comp, p_comp, v_mult, atr_mult)

    close = df["close"]

    # --- ENTRADA ---
    # Cierre por encima del máximo Donchian previo (ruptura confirmada al cierre)
    breakout_up = close > ind["donchian_high"]

    # Contracción previa: rango medio reciente por debajo del percentil p del rango histórico
    was_compressed = ind["is_compressed"].astype(bool)

    # Confirmación por expansión de actividad: volumen de la barra de ruptura
    # supera v_mult veces su media reciente
    volume_expansion = ind["vol_ratio"] > v_mult

    entries = breakout_up & was_compressed & volume_expansion
    entries = entries.fillna(False)

    # --- SALIDA ---
    # Trailing stop dinámico: se recalcula sobre el máximo de cierre alcanzado
    # DESDE la entrada en adelante, usando solo información pasada (expanding).
    atr = ind["atr"]
    running_max_close = close.expanding(min_periods=1).max()
    trailing_stop = running_max_close - atr_mult * atr

    exit_trailing = close < trailing_stop
    exit_donchian = close < ind["donchian_low"]

    exits = (exit_trailing | exit_donchian).fillna(False)

    return entries, exits