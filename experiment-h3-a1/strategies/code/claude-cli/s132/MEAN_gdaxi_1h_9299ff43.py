import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "trend_n": (20, 200, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

# Barra 1h que cubre 09:00-10:00 CET: primera barra de la sesión europea de contado.
SESSION_OPEN_HOUR = 9
# Barra 1h que cubre 17:00-18:00 CET: última barra de sesión antes del cierre del contado.
SESSION_CLOSE_HOUR = 17


def _atr_pct(df, atr_n):
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR normalizado por precio, para que sea comparable en magnitud con
    # r_noche (que es un retorno fraccional). Sin esta normalización las
    # comparaciones quedan en escalas distintas (puntos de índice vs.
    # fracción) y la condición de entrada no llega a cumplirse nunca.
    return atr / close


def _core(df, gap_k, atr_n, trend_n):
    close = df["close"]
    hour = df.index.hour

    atr_pct = _atr_pct(df, atr_n)
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    is_first_bar = hour == SESSION_OPEN_HOUR
    is_last_bar = hour == SESSION_CLOSE_HOUR

    # Cierre de la última barra de sesión europea, propagado hacia adelante.
    # ffill() solo copia hacia adelante valores ya observados (pasados o el
    # actual), nunca mira al futuro, así que en la barra de apertura (que no
    # es la barra de cierre) el valor propagado es siempre el cierre de la
    # sesión hábil anterior.
    prev_session_close = close.where(is_last_bar).ffill()

    r_noche = close / prev_session_close - 1.0
    gap_threshold = -gap_k * atr_pct
    close_vs_sma = close / sma_trend - 1.0

    return atr_pct, sma_trend, is_first_bar, r_noche, gap_threshold, close_vs_sma


def indicators(df, gap_k, atr_n, trend_n, hold_bars, stop_atr):
    atr_pct, sma_trend, is_first_bar, r_noche, gap_threshold, close_vs_sma = _core(
        df, gap_k, atr_n, trend_n
    )

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["sma_trend"] = sma_trend
    out["close_vs_sma"] = close_vs_sma
    out["r_noche"] = r_noche.where(is_first_bar)
    out["gap_threshold"] = gap_threshold
    out["stop_threshold"] = -stop_atr * atr_pct
    # hold_bars no genera un indicador continuo propio (es un conteo de
    # barras de salida), pero sí determina el momento de la salida en
    # generate_signals.
    out["hold_bars_ref"] = float(hold_bars)
    return out


def generate_signals(df, gap_k, atr_n, trend_n, hold_bars, stop_atr):
    close = df["close"]
    atr_pct, sma_trend, is_first_bar, r_noche, gap_threshold, _ = _core(
        df, gap_k, atr_n, trend_n
    )

    # Condición 1: caída nocturna atípica (magnitud del hueco por encima de
    # gap_k veces la volatilidad reciente normalizada).
    # Condición 2: filtro de régimen sobre una media larga (trend_n amplio),
    # de modo que un único hueco nocturno apenas mueve la media y no se
    # autocontradice con la caída que se está comprando.
    entry_ok = is_first_bar & (r_noche < gap_threshold) & (close > sma_trend)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entry_ok_vals = entry_ok.values
    atr_pct_vals = atr_pct.values

    in_position = False
    entry_price = np.nan
    stop_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            trade_return = close_vals[i] / entry_price - 1.0
            hit_stop = trade_return < stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                bars_in_trade = 0
        else:
            a = atr_pct_vals[i]
            c = close_vals[i]
            if entry_ok_vals[i] and not np.isnan(a) and not np.isnan(c):
                entries.iloc[i] = True
                in_position = True
                entry_price = c
                stop_level = -stop_atr * a
                bars_in_trade = 0

    return entries, exits