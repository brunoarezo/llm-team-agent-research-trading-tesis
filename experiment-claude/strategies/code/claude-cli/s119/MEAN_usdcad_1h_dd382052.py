import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversión intradía normalizada por rango en USDCAD con filtro de régimen
# ---------------------------------------------------------------------------
# Tesis: el flujo corporativo canadiense (exportadores/importadores) ejecuta
# por calendario, no por nivel, y actúa como resorte de reversión cuando un
# desplazamiento intradía no trae información. Se mide el desplazamiento
# normalizado por ATR (no por desviación de cierres) para que la banda no se
# infle tarde ante rupturas reales. Solo se opera quando el régimen de largo
# plazo es lateral/alcista (media larga no cae): ahí el flujo comercial
# domina el libro. Solo largos.
#
# Parámetros libres (5):
#   ma_n      -> ventana de la media corta de referencia (objetivo de salida)
#   atr_n     -> ventana del ATR (normalización del desplazamiento y del stop)
#   band_k    -> umbral de desplazamiento normalizado para disparar la entrada
#   trend_n   -> ventana de la media larga (filtro de régimen)
#   stop_atr  -> distancia del stop en múltiplos de ATR
#
# El resto (slope_lag, max_hold) se derivan deterministamente de los
# parámetros anteriores para no exceder el límite de 5 parámetros libres,
# pero siguen dependiendo de ellos (moverlos también mueve slope_lag/max_hold).

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "band_k": (0.5, 3.0, "float"),
    "trend_n": (20, 120, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, ma_n, atr_n, band_k, trend_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma_ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    # slope_lag derivado de trend_n (no es un parámetro libre adicional)
    slope_lag = int(max(5, trend_n // 4))
    sma_trend_prev = sma_trend.shift(slope_lag)

    displacement = (sma_ma - close) / atr
    midpoint = (high + low) / 2.0
    regime_ok = sma_trend >= sma_trend_prev
    rejection = close > midpoint

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma_ma": sma_ma,
            "sma_trend": sma_trend,
            "sma_trend_prev": sma_trend_prev,
            "displacement": displacement,
            "regime_ok": regime_ok.astype(bool),
            "rejection": rejection.astype(bool),
            "midpoint": midpoint,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, band_k, trend_n, stop_atr):
    ind = indicators(df, ma_n, atr_n, band_k, trend_n, stop_atr)
    close = df["close"]

    displacement = ind["displacement"]
    sma_ma = ind["sma_ma"]
    atr = ind["atr"]

    signal_ok = (
        (displacement > band_k)
        & ind["regime_ok"]
        & ind["rejection"]
        & displacement.notna()
        & sma_ma.notna()
        & atr.notna()
    )

    # max_hold derivado de ma_n (ventana del objetivo de reversión), no es
    # un parámetro libre adicional pero sí depende de un parámetro libre.
    max_hold = int(max(10, 3 * ma_n))

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_bar = -1

    close_vals = close.values
    sma_ma_vals = sma_ma.values
    atr_vals = atr.values
    signal_vals = signal_ok.values

    for i in range(n):
        if not in_position:
            if signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_bar = i
        else:
            bars_held = i - entry_bar
            c = close_vals[i]
            target_hit = (not np.isnan(sma_ma_vals[i])) and (c >= sma_ma_vals[i])
            stop_price = entry_price - stop_atr * entry_atr
            stop_hit = (not np.isnan(entry_atr)) and (c < stop_price)
            time_hit = bars_held >= max_hold

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_bar = -1

    return entries, exits