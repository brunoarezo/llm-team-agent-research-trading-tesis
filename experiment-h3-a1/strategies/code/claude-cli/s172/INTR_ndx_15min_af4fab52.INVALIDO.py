import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "W": (1, 5, "int"),        # barras de 15min antes del cierre de sesion en las que se evalua/entra
    "T": (0.1, 1.2, "float"),  # multiplo de ATR diario (en pct) exigido a la caida intradia
    "A": (5, 30, "int"),       # periodo del ATR diario
    "vol_mult": (0.5, 2.0, "float"),  # multiplo sobre la mediana de volumen de la misma franja horaria
}

_VOL_LOOKBACK_DAYS = 20  # ventana fija (no libre) para la mediana de volumen por franja horaria


def _day_key(df):
    return df.index.floor("D")


def _session_structure(df, W):
    day = _day_key(df)
    day_series = pd.Series(day, index=df.index)

    pos_in_day = day_series.groupby(day_series).cumcount()
    day_len = day_series.groupby(day_series).transform("size")
    last_pos = day_len - 1
    entry_pos = (last_pos - int(W)).clip(lower=0)

    is_last_bar = pos_in_day == last_pos
    is_entry_bar = (pos_in_day == entry_pos) & (entry_pos < last_pos)

    return day_series, is_entry_bar, is_last_bar


def _daily_atr_pct_prior(df, day_series, A):
    daily = df.groupby(day_series).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(int(A), min_periods=int(A)).mean()
    atr_pct = atr / prev_close
    # se usa el ATR ya cerrado del dia anterior: nunca el de la sesion en curso
    atr_pct_prior = atr_pct.shift(1)

    return day_series.map(atr_pct_prior)


def _volume_median_prior(df, day_series):
    tod = df.index.time
    aux = pd.DataFrame({"volume": df["volume"].to_numpy(), "tod": tod}, index=df.index)
    # mismo slot horario, distintos dias: se ordena por tiempo natural del index
    med = aux.groupby("tod")["volume"].transform(
        lambda s: s.shift(1).rolling(
            _VOL_LOOKBACK_DAYS, min_periods=max(5, _VOL_LOOKBACK_DAYS // 2)
        ).median()
    )
    return med


def indicators(df, W, T, A, vol_mult):
    day_series, is_entry_bar, is_last_bar = _session_structure(df, W)

    session_open = df.groupby(day_series)["open"].transform("first")
    cum_ret = df["close"] / session_open - 1.0

    atr_pct_prior = _daily_atr_pct_prior(df, day_series, A)
    threshold = -float(T) * atr_pct_prior

    vol_median_prior = _volume_median_prior(df, day_series)
    volume_ratio = df["volume"] / vol_median_prior

    out = pd.DataFrame(index=df.index)
    out["cum_ret_sesion"] = cum_ret
    out["atr_pct_prior"] = atr_pct_prior
    out["umbral_caida"] = threshold
    out["volume_ratio"] = volume_ratio
    out["vol_mult_umbral"] = float(vol_mult)
    out["is_entry_bar"] = is_entry_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)

    return out


def generate_signals(df, W, T, A, vol_mult):
    day_series, is_entry_bar, is_last_bar = _session_structure(df, W)

    session_open = df.groupby(day_series)["open"].transform("first")
    cum_ret = df["close"] / session_open - 1.0

    atr_pct_prior = _daily_atr_pct_prior(df, day_series, A)
    threshold = -float(T) * atr_pct_prior

    vol_median_prior = _volume_median_prior(df, day_series)
    volume_ratio = df["volume"] / vol_median_prior

    condicion_caida = (cum_ret < 0) & (cum_ret < threshold)
    condicion_volumen = volume_ratio > float(vol_mult)

    entries = is_entry_bar & condicion_caida & condicion_volumen
    entries = entries.fillna(False).astype(bool)

    exits = is_last_bar.fillna(False).astype(bool)

    return entries, exits