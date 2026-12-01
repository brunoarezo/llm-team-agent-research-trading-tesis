import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "vol_lookback": (20, 120, "int"),
    "vol_pct": (0.05, 0.6, "float"),
    "session_end_hour": (14, 23, "int"),
}


def _daily_vol_rank(df, atr_len, vol_lookback):
    """Reconstruye, a nivel diario, el ATR% rezagado y su percentil histórico.
    Todo lo que entra en el día t usa únicamente información de días <= t-1."""
    daily = df.resample("D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(how="all")

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_d = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Se rezagan un día: lo que esté disponible al ENTRAR en el día t solo
    # puede usar días completos ya cerrados (hasta t-1), nunca agregados de t.
    atr_prev = atr_d.shift(1)
    close_prev = daily["close"].shift(1)

    vol_ratio = atr_prev / close_prev

    vol_rank = vol_ratio.rolling(vol_lookback, min_periods=vol_lookback).rank(pct=True)

    return vol_ratio, vol_rank


def indicators(df, atr_len, vol_lookback, vol_pct, session_end_hour):
    vol_ratio, vol_rank = _daily_vol_rank(df, atr_len, vol_lookback)

    dates = df.index.normalize()
    vol_ratio_h = dates.map(vol_ratio)
    vol_rank_h = dates.map(vol_rank)

    out = pd.DataFrame(index=df.index)
    out["atr_pct_prev_day"] = np.asarray(vol_ratio_h, dtype=float)
    out["vol_percentile"] = np.asarray(vol_rank_h, dtype=float)
    out["is_session_close_bar"] = (df.index.hour == session_end_hour).astype(int)
    out["is_first_bar_of_day"] = (dates != pd.Series(dates, index=df.index).shift(1)).astype(int)
    return out


def generate_signals(df, atr_len, vol_lookback, vol_pct, session_end_hour):
    vol_ratio, vol_rank = _daily_vol_rank(df, atr_len, vol_lookback)

    dates = df.index.normalize()
    vol_rank_h = pd.Series(np.asarray(dates.map(vol_rank), dtype=float), index=df.index)

    last_bar = df.index.hour == session_end_hour
    low_vol_regime = vol_rank_h <= vol_pct

    entries = last_bar & low_vol_regime & vol_rank_h.notna()

    date_series = pd.Series(dates, index=df.index)
    first_bar_of_day = date_series != date_series.shift(1)

    exits = first_bar_of_day

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits