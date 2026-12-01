import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tokyo_close_hour": (2, 10, "int"),
    "slow_ma": (20, 120, "int"),
    "close_pos_max": (0.4, 0.9, "float"),
    "ret_max": (0.003, 0.03, "float"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, tokyo_close_hour, slow_ma, close_pos_max, ret_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia lenta: filtro de estructura alcista (solo close cerrado).
    sma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    # Posicion del cierre dentro del rango de la propia barra.
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    # Barra cuyo cierre coincide con la hora de cierre de Tokio (UTC).
    is_tokyo_close = (df.index.hour == tokyo_close_hour).astype(float)
    mask = is_tokyo_close.astype(bool)

    # Precio de cierre de Tokio de la sesion previa, ya materializado:
    # se propaga hacia adelante solo con datos pasados (ffill) y se
    # retrasa una barra para excluir el propio cierre de hoy.
    tokyo_closes = close.where(mask)
    last_tokyo_close = tokyo_closes.ffill()
    prev_tokyo_close = last_tokyo_close.shift(1)

    ret_session = (close - prev_tokyo_close) / prev_tokyo_close

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "close_pos": close_pos,
            "is_tokyo_close": is_tokyo_close,
            "prev_tokyo_close": prev_tokyo_close,
            "ret_session": ret_session,
            "close_pos_max_thr": pd.Series(close_pos_max, index=df.index),
            "ret_max_thr": pd.Series(ret_max, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, tokyo_close_hour, slow_ma, close_pos_max, ret_max, hold_bars):
    ind = indicators(
        df,
        tokyo_close_hour=tokyo_close_hour,
        slow_ma=slow_ma,
        close_pos_max=close_pos_max,
        ret_max=ret_max,
        hold_bars=hold_bars,
    )

    close = df["close"]
    is_tokyo_close = ind["is_tokyo_close"].astype(bool)

    trend_ok = close > ind["sma_slow"]
    close_not_top = ind["close_pos"] < close_pos_max
    session_ret_ok = ind["ret_session"].abs() < ret_max

    entries = (is_tokyo_close & trend_ok & close_not_top & session_ret_ok).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits