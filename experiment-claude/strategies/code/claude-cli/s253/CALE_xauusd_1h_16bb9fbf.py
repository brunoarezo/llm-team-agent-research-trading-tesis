import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (5, 30, "int"),
    "k_banda": (0.2, 3.0, "float"),
    "k_target": (0.5, 4.0, "float"),
    "hold_bars": (4, 72, "int"),
    "hora_entrada": (0, 23, "int"),
}

_DIA_ENTRADA = 1  # martes (lunes=0) — corte fijo por dia de la semana, permitido explicitamente


def _daily_session_frame(df):
    # Agrega las barras horarias en sesiones diarias completas.
    # Se agrupa por fecha calendario (no por resample con freq fija) para no
    # depender de que el indice tenga una frecuencia uniforme.
    day_key = pd.Index(df.index.date)
    g = df.groupby(day_key)
    daily = pd.DataFrame(
        {
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
        }
    )
    daily = daily.sort_index()
    return daily


def _session_features(df, n_media):
    daily = _daily_session_frame(df)

    prev_close_intraday = daily["close"].shift(1)  # shift posicional, sin freq
    true_range = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close_intraday).abs(),
            (daily["low"] - prev_close_intraday).abs(),
        ],
        axis=1,
    ).max(axis=1)

    sma = daily["close"].rolling(n_media, min_periods=n_media).mean()
    atr = true_range.rolling(n_media, min_periods=n_media).mean()
    median_vol = daily["volume"].rolling(n_media, min_periods=n_media).median()

    # Todo queda referido a la sesion anterior COMPLETA: se desplaza una
    # posicion (no por fecha/frecuencia) para que en el dia D solo se vea
    # informacion cerrada hasta el dia D-1.
    feat_daily = pd.DataFrame(
        {
            "prev_close": daily["close"].shift(1),
            "prev_sma": sma.shift(1),
            "prev_atr": atr.shift(1),
            "prev_volume": daily["volume"].shift(1),
            "prev_median_vol": median_vol.shift(1),
        }
    )

    day_key = pd.Index(df.index.date)
    aligned = feat_daily.reindex(day_key)
    aligned.index = df.index
    return aligned


def indicators(df, n_media, k_banda, k_target, hold_bars, hora_entrada):
    feat = _session_features(df, n_media)

    atr_safe = feat["prev_atr"].where(feat["prev_atr"] > 0.0)
    vol_safe = feat["prev_median_vol"].where(feat["prev_median_vol"] > 0.0)

    weakness = feat["prev_sma"] - feat["prev_close"]
    weakness_in_atr = weakness / atr_safe
    volume_ratio = feat["prev_volume"] / vol_safe

    out = pd.DataFrame(
        {
            "prev_session_close": feat["prev_close"],
            "prev_session_sma": feat["prev_sma"],
            "prev_session_atr": feat["prev_atr"],
            "prev_session_volume": feat["prev_volume"],
            "prev_session_median_volume": feat["prev_median_vol"],
            "weakness_in_atr": weakness_in_atr,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_media, k_banda, k_target, hold_bars, hora_entrada):
    feat = _session_features(df, n_media)

    weakness = feat["prev_sma"] - feat["prev_close"]
    cond_weak = (weakness > 0.0) & (weakness < k_banda * feat["prev_atr"])
    cond_vol = feat["prev_volume"] > feat["prev_median_vol"]
    cond_time = pd.Series(
        (df.index.dayofweek == _DIA_ENTRADA) & (df.index.hour == hora_entrada),
        index=df.index,
    )
    valid = (
        feat["prev_atr"].notna()
        & (feat["prev_atr"] > 0.0)
        & feat["prev_median_vol"].notna()
        & feat["prev_close"].notna()
        & feat["prev_sma"].notna()
    )

    entries = (cond_time & cond_weak & cond_vol & valid).fillna(False)

    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), positions, -1)
    last_entry_pos = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()
    has_entry = last_entry_pos.notna()
    bars_since_entry = pd.Series(positions, index=df.index) - last_entry_pos

    entry_price = df["close"].where(entries).ffill()
    entry_atr = feat["prev_atr"].where(entries).ffill()

    target_hit = has_entry & (df["close"] > (entry_price + k_target * entry_atr))
    time_hit = has_entry & (bars_since_entry >= hold_bars)

    exits = (target_hit | time_hit).fillna(False)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits