import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_end_hour": (14, 18, "int"),
    "mid_end_hour": (17, 21, "int"),
    "vol_pct_lookback": (10, 40, "int"),
    "vol_pct_threshold": (0.1, 0.5, "float"),
    "atr_stop_mult": (1.0, 4.0, "float"),
}


def _session_hour(df):
    return df.index.hour + df.index.minute / 60.0


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, open_end_hour, mid_end_hour, vol_pct_lookback, vol_pct_threshold, atr_stop_mult):
    hour = _session_hour(df)
    date = df.index.normalize()

    # Franja de apertura: desde 14:30 hasta open_end_hour (parametrizado, base 16:00 -> 16h)
    open_window_mask = (hour >= 14.5) & (hour < open_end_hour)
    # Franja de mediodía/tarde: desde open_end_hour hasta mid_end_hour (base 16:30-18:30 -> aqui parametrizado)
    mid_window_mask = (hour >= open_end_hour) & (hour < mid_end_hour)

    open_low_series = df["low"].where(open_window_mask)
    # mínimo de la franja de apertura, calculado solo con barras ya vistas ese día (expanding por día)
    open_window_min = (
        open_low_series.groupby(date).cummin()
    )
    # propagar hacia adelante dentro del día una vez terminada la franja de apertura
    open_window_min_ffill = open_window_min.groupby(date).ffill()

    # volumen (tics) por barra
    vol = df["volume"]

    # promedio móvil de 20 sesiones (aprox 20*n_barras_por_dia observaciones anteriores en la misma hora del día)
    # aproximamos agrupando por "hora de barra" y aplicando rolling causal sobre esa subserie
    bar_hour_key = df.index.hour * 100 + df.index.minute
    vol_by_hour_avg = (
        vol.groupby(bar_hour_key)
        .apply(lambda s: s.shift(1).rolling(vol_pct_lookback, min_periods=max(3, vol_pct_lookback // 2)).mean())
    )
    # apply con groupby puede devolver multiindex; alineamos por índice original
    if isinstance(vol_by_hour_avg.index, pd.MultiIndex):
        vol_by_hour_avg = vol_by_hour_avg.droplevel(0)
    vol_by_hour_avg = vol_by_hour_avg.reindex(df.index)

    vol_ratio = vol / vol_by_hour_avg

    # ATR(20) en barras de 30min
    tr = _true_range(df)
    atr20 = tr.rolling(20, min_periods=10).mean()

    out = pd.DataFrame(
        {
            "open_window_min": open_window_min_ffill,
            "vol_ratio_to_hour_avg": vol_ratio,
            "atr20": atr20,
            "mid_window_mask": mid_window_mask.astype(int),
        },
        index=df.index,
    )
    out["low_below_open_min"] = (df["low"] < out["open_window_min"]).astype(int)
    out["close_below_open_min"] = (df["close"] < out["open_window_min"]).astype(int)
    out["low_vol_flag"] = (out["vol_ratio_to_hour_avg"] < vol_pct_threshold).astype(int)
    return out


def generate_signals(df, open_end_hour, mid_end_hour, vol_pct_lookback, vol_pct_threshold, atr_stop_mult):
    ind = indicators(
        df,
        open_end_hour,
        mid_end_hour,
        vol_pct_lookback,
        vol_pct_threshold,
        atr_stop_mult,
    )

    hour = _session_hour(df)
    date = df.index.normalize()

    in_mid_window = ind["mid_window_mask"] == 1
    price_below_open_min = df["close"] < ind["open_window_min"]
    low_volume = ind["vol_ratio_to_hour_avg"] < vol_pct_threshold

    entries = (in_mid_window & price_below_open_min & low_volume).fillna(False)
    entries = entries & ind["open_window_min"].notna() & ind["vol_ratio_to_hour_avg"].notna()

    # --- Salidas ---
    # 1) cierre de la sesión de contado (última barra del día, aprox 20:30-20:55 GMT)
    is_session_close_bar = (hour >= 20.5)

    # 2) recuperación del mínimo de la franja de apertura
    reclaim_open_min = df["close"] >= ind["open_window_min"]

    # 3) stop por múltiplo de ATR(20) 30min: usamos una aproximación intrabarra,
    #    comparando el low de la barra actual contra el close de la barra anterior
    #    menos atr_stop_mult * ATR (sin usar información futura).
    prev_close = df["close"].shift(1)
    stop_level = prev_close - atr_stop_mult * ind["atr20"]
    stop_hit = df["low"] <= stop_level

    exits_raw = (is_session_close_bar | reclaim_open_min | stop_hit).fillna(False)

    # las salidas solo son relevantes una vez que hay posiciones abiertas ese día;
    # como el motor de portfolio se encarga del estado de posición, devolvemos
    # la señal booleana completa alineada al índice.
    exits = exits_raw & (~in_mid_window | reclaim_open_min | stop_hit)

    entries = entries.reindex(df.index).fillna(False)
    exits = exits.reindex(df.index).fillna(False)

    return entries, exits