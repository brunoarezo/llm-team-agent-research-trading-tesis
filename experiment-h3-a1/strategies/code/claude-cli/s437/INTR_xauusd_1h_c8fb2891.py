import numpy as np
import pandas as pd

PARAM_SPACE = {
    "asian_start_hour": (0, 23, "int"),
    "hold_hours": (2, 10, "int"),
    "prev_down_pct": (0.0, 1.0, "float"),
    "sma_len": (0, 300, "int"),
}


def _us_session_down_pct(df):
    """Para cada barra devuelve el % de caida (close-open)/open*100 de la
    ultima ventana americana (13:00-21:00 UTC) ya CERRADA al momento de esa
    barra. No usa informacion futura: solo mapea el resultado de una ventana
    diaria que ya termino hacia las barras posteriores a su cierre."""
    idx = df.index
    hours = idx.hour
    date_only = idx.normalize()

    open13 = df["open"].where(hours == 13)
    close20 = df["close"].where(hours == 20)

    grp_open = open13.groupby(date_only).max()
    grp_close = close20.groupby(date_only).max()

    daily_down_pct = (grp_close - grp_open) / grp_open * 100.0

    # La ventana de una fecha d queda cerrada recien tras la barra de hour==20
    # de ese mismo dia. Cualquier barra con hour>=21 del mismo dia, o con
    # hour<21 del dia siguiente, ya puede usar ese resultado sin lookahead.
    shifted_date = date_only - pd.Timedelta(days=1)
    relevant_date = np.where(hours < 21, shifted_date, date_only)
    relevant_date = pd.DatetimeIndex(relevant_date)

    mapped = pd.Series(relevant_date, index=df.index).map(daily_down_pct)
    return mapped


def indicators(df, asian_start_hour, hold_hours, prev_down_pct, sma_len):
    us_down_pct = _us_session_down_pct(df)

    if sma_len and sma_len > 0:
        sma = df["close"].rolling(window=int(sma_len), min_periods=int(sma_len)).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    close_vs_sma = df["close"] - sma

    out = pd.DataFrame(
        {
            "us_session_down_pct": us_down_pct,
            "sma": sma,
            "close_vs_sma": close_vs_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, asian_start_hour, hold_hours, prev_down_pct, sma_len):
    ind = indicators(df, asian_start_hour, hold_hours, prev_down_pct, sma_len)

    hours = df.index.hour

    us_weak = ind["us_session_down_pct"] <= -float(prev_down_pct)
    us_weak = us_weak.fillna(False)

    if sma_len and sma_len > 0:
        trend_ok = df["close"] > ind["sma"]
        trend_ok = trend_ok.fillna(False)
    else:
        trend_ok = pd.Series(True, index=df.index)

    is_start_hour = hours == int(asian_start_hour)

    entries = is_start_hour & us_weak & trend_ok
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(int(hold_hours), fill_value=False).astype(bool)

    return entries, exits