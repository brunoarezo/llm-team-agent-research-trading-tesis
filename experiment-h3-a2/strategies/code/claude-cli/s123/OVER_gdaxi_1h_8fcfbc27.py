import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 20, "int"),      # hora UTC que marca el cierre de contado europeo
    "session_bars": (5, 14, "int"),      # barras que cubren la sesión europea (y ventana de ATR)
    "min_move": (0.1, 1.5, "float"),     # umbral de caída diaria en múltiplos de ATR%
    "trend_gap": (0.5, 4.0, "float"),    # distancia máxima (en ATR) por debajo de la media de tendencia
    "hold_bars": (10, 24, "int"),        # barras que se mantiene la posición tras la entrada
}


def indicators(df, hora_cierre, session_bars, min_move, trend_gap, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range / ATR, calculado solo con datos ya cerrados (ventana trailing)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=session_bars, min_periods=session_bars).mean()
    atr_pct = atr / close

    # Retorno de la sesión europea ya materializada (comparación contra 'session_bars' barras atrás)
    ret_dia = np.log(close / close.shift(session_bars))

    # Media de tendencia estructural: ventana de ~5 sesiones (una semana europea), derivada de session_bars
    trend_n = 5 * session_bars
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()
    dist_trend_atr = (close - trend_ma) / atr.replace(0.0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_bar = (hour == hora_cierre).astype(int)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "ret_dia": ret_dia,
            "trend_ma": trend_ma,
            "dist_trend_atr": dist_trend_atr,
            "is_close_bar": is_close_bar,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, session_bars, min_move, trend_gap, hold_bars):
    ind = indicators(df, hora_cierre, session_bars, min_move, trend_gap, hold_bars)

    is_close_bar = ind["is_close_bar"] == 1
    down_day = ind["ret_dia"] < 0
    magnitude_ok = ind["ret_dia"].abs() > (min_move * ind["atr_pct"])
    trend_ok = ind["dist_trend_atr"] > -trend_gap

    entries = (is_close_bar & down_day & magnitude_ok & trend_ok).fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = np.flatnonzero(entries.values)
    exit_idx = entry_idx + hold_bars
    valid = exit_idx < n
    exits.iloc[exit_idx[valid]] = True

    return entries, exits