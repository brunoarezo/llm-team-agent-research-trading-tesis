import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (6, 20, "int"),
    "sma_n": (10, 100, "int"),
    "umbral_caida": (0.3, 5.0, "float"),
    "hold_bars": (1, 3, "int"),
}


def _prev_session_return(df):
    date_key = df.index.normalize()
    date_key_series = pd.Series(date_key, index=df.index)

    daily_open = df["open"].groupby(date_key).first()
    daily_close = df["close"].groupby(date_key).last()
    daily_return = (daily_close / daily_open) - 1.0

    prev_daily_return = daily_return.shift(1)
    prev_session_return = date_key_series.map(prev_daily_return)
    prev_session_return.index = df.index
    return prev_session_return


def indicators(df, hora_cierre, sma_n, umbral_caida, hold_bars):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    dist_pct = (close - sma) / sma * 100.0

    prev_session_return = _prev_session_return(df)
    prev_session_return_pct = prev_session_return * 100.0

    hour = pd.Series(df.index.hour, index=df.index, dtype=float)
    session_bar_flag = (hour == float(hora_cierre)).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "dist_pct": dist_pct,
            "prev_session_return_pct": prev_session_return_pct,
            "hour": hour,
            "session_bar_flag": session_bar_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, sma_n, umbral_caida, hold_bars):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    structure_ok = close > sma

    prev_session_return = _prev_session_return(df)
    drawdown_ok = prev_session_return >= -(umbral_caida / 100.0)
    drawdown_ok = drawdown_ok.fillna(False)

    session_bar = pd.Series(df.index.hour == hora_cierre, index=df.index)

    entries = session_bar & structure_ok & drawdown_ok
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits