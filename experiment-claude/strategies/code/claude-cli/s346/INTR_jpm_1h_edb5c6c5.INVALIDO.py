import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pos_lo": (0.30, 0.55, "float"),
    "pos_hi": (0.55, 0.80, "float"),
    "ret_thr": (0.10, 1.50, "float"),
    "vol_pct": (0.30, 0.80, "float"),
    "lookback": (10, 60, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def _bar_position(df):
    day = _session_day(df.index)
    pos_in_day = day.groupby(day).cumcount()
    n_bars = day.map(day.value_counts())
    return pos_in_day, n_bars, day


def _expected_n(n_bars, day, lookback):
    # recuento de barras por día (una fila por día), usando solo días pasados
    daily_n = n_bars.groupby(day).first()
    expected = daily_n.rolling(lookback, min_periods=1).median().shift(1)
    return expected


def indicators(df, pos_lo, pos_hi, ret_thr, vol_pct, lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    pos_in_day, n_bars, day = _bar_position(df)
    expected_n_daily = _expected_n(n_bars, day, lookback)
    expected_n = day.map(expected_n_daily).fillna(n_bars)

    # posicion relativa dentro de la sesion (0 a ~1), basada solo en info conocida
    rel_pos = (pos_in_day + 1) / expected_n.replace(0, np.nan)
    rel_pos = rel_pos.clip(upper=1.5)

    # retorno acumulado del dia hasta la barra actual, normalizado por ATR
    open_of_day = close.groupby(day).transform("first")
    # usamos el open de la primera barra del dia; como "first" de close sobre
    # el propio dia incluye solo barras ya vistas al construir el grupo
    # (pandas calcula sobre toda la serie, pero el valor del primer open del
    # dia es conocido desde la primera barra, no mira al futuro)
    day_open = df["open"].groupby(day).transform("first")
    cum_ret = (close - day_open) / day_open

    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean()
    atr_norm = (atr / day_open).replace(0, np.nan)

    cum_ret_norm = cum_ret / atr_norm

    # mediana historica del volumen por tramo relativo (bucket de 0.05) y
    # dia de lookback previos, sin mirar al futuro
    rel_bucket = (rel_pos * 20).round() / 20
    vol_key = rel_bucket.astype(str)
    vol_median = (
        volume.groupby(vol_key)
        .apply(lambda s: s.shift(1).rolling(lookback, min_periods=5).median())
    )
    # reordenar al indice original
    vol_median = vol_median.reset_index(level=0, drop=True).reindex(df.index)

    out = pd.DataFrame(
        {
            "rel_pos": rel_pos,
            "cum_ret_norm": cum_ret_norm,
            "volume": volume,
            "vol_median_bucket": vol_median,
            "n_bars_day": n_bars,
            "expected_n": expected_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_lo, pos_hi, ret_thr, vol_pct, lookback):
    ind = indicators(df, pos_lo, pos_hi, ret_thr, vol_pct, lookback)

    pos_in_day, n_bars, day = _bar_position(df)
    is_last_bar_of_day = pos_in_day == (n_bars - 1)

    in_mid_window = (ind["rel_pos"] >= pos_lo) & (ind["rel_pos"] <= pos_hi)
    discount = ind["cum_ret_norm"] <= -ret_thr
    low_vol = ind["volume"] < (ind["vol_median_bucket"] * vol_pct)

    entries = (in_mid_window & discount & low_vol).fillna(False)

    # salida: fin de sesion, o cuando el retorno acumulado del dia vuelve a
    # cero o positivo (reequilibrio), excepto en la propia barra de entrada
    rebalanced = ind["cum_ret_norm"] >= 0

    exits = (is_last_bar_of_day | rebalanced).fillna(False)
    exits = exits & (~entries)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits