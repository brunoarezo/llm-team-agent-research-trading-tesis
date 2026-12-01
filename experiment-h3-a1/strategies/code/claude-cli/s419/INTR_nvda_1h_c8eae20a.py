import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barra_senal": (1, 5, "int"),
    "pct_cierre": (0.5, 0.9, "float"),
    "mult_vol": (0.8, 2.0, "float"),
    "sl_atr": (0.5, 3.0, "float"),
}


def _session_building_blocks(df):
    """Construye bloques intermedios sin usar información futura."""
    dates = pd.Series(df.index.date, index=df.index)

    # Posición de la barra dentro de la sesión (1 = primera barra del día).
    bar_pos = dates.groupby(dates).cumcount() + 1
    bar_pos.index = df.index

    # OHLC diario completo, solo para marcar el cierre de sesiones YA TERMINADAS.
    daily = df.groupby(dates).agg(day_open=("open", "first"), day_close=("close", "last"))
    daily_ret = daily["day_close"] / daily["day_open"] - 1.0
    # El retorno de la sesión previa (shift(1)) se conoce por completo antes de
    # que empiece la sesión actual: no hay fuga de información.
    prev_day_ret_by_date = daily_ret.shift(1)
    prev_day_ret = dates.map(prev_day_ret_by_date)
    prev_day_ret.index = df.index

    # Rango de la propia barra (dato contemporáneo, no futuro).
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pct_rank = (df["close"] - df["low"]) / rng

    # Volumen relativo a la media histórica del volumen en esa MISMA posición
    # de barra, usando solo sesiones anteriores (shift(1) + rolling hacia atrás).
    bar_pos_named = bar_pos.rename("bar_pos")
    vol_mean_pos = (
        df["volume"]
        .groupby(bar_pos_named)
        .transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    )
    vol_ratio = df["volume"] / vol_mean_pos

    # ATR(14) horario clásico, usando solo el cierre de la barra anterior.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # Último tramo de la sesión regular: regla de reloj fija (NVDA 9:30-16:00,
    # barras horarias -> la última barra comienza a las 15:xx). No depende del
    # tamaño real de la sesión del día (eso sí sería fuga de información).
    is_last_bar = (df.index.hour == 15).astype(bool)
    is_last_bar = pd.Series(is_last_bar, index=df.index)

    return {
        "dates": dates,
        "bar_pos": bar_pos,
        "prev_day_ret": prev_day_ret,
        "close_pct_rank": close_pct_rank,
        "vol_ratio": vol_ratio,
        "atr": atr,
        "is_last_bar": is_last_bar,
    }


def indicators(df, barra_senal, pct_cierre, mult_vol, sl_atr):
    blocks = _session_building_blocks(df)

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = blocks["bar_pos"]
    out["prev_day_ret"] = blocks["prev_day_ret"]
    out["close_pct_rank"] = blocks["close_pct_rank"]
    out["vol_ratio"] = blocks["vol_ratio"]
    out["atr"] = blocks["atr"]
    out["is_last_bar"] = blocks["is_last_bar"].astype(float)

    signal_bar_candidate = (
        (blocks["bar_pos"] == barra_senal)
        & (blocks["prev_day_ret"] < 0)
        & (blocks["close_pct_rank"] >= pct_cierre)
        & (blocks["vol_ratio"] >= mult_vol)
    )
    out["entry_candidate"] = signal_bar_candidate.astype(float)

    entry_price_raw = df["close"].where(signal_bar_candidate)
    entry_price_ffill = entry_price_raw.groupby(blocks["dates"]).ffill()
    entry_atr_raw = blocks["atr"].where(signal_bar_candidate)
    entry_atr_ffill = entry_atr_raw.groupby(blocks["dates"]).ffill()

    stop_level = entry_price_ffill - sl_atr * entry_atr_ffill
    out["entry_price_ffill"] = entry_price_ffill
    out["stop_level"] = stop_level

    return out


def generate_signals(df, barra_senal, pct_cierre, mult_vol, sl_atr):
    blocks = _session_building_blocks(df)

    entries = (
        (blocks["bar_pos"] == barra_senal)
        & (blocks["prev_day_ret"] < 0)
        & (blocks["close_pct_rank"] >= pct_cierre)
        & (blocks["vol_ratio"] >= mult_vol)
    )
    entries = entries.fillna(False)

    entry_price_raw = df["close"].where(entries)
    entry_price_ffill = entry_price_raw.groupby(blocks["dates"]).ffill()
    entry_atr_raw = blocks["atr"].where(entries)
    entry_atr_ffill = entry_atr_raw.groupby(blocks["dates"]).ffill()

    stop_level = entry_price_ffill - sl_atr * entry_atr_ffill

    # El stop solo puede activarse en barras posteriores a la de entrada
    # (en la propia barra de entrada no hay exposición previa que proteger).
    sl_hit = (df["low"] <= stop_level) & entry_price_ffill.notna() & (~entries)
    sl_hit = sl_hit.fillna(False)

    is_last_bar = blocks["is_last_bar"].fillna(False)

    exits = (is_last_bar | sl_hit).fillna(False)

    return entries.astype(bool), exits.astype(bool)