import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (0.5, 2.5, "float"),          # múltiplo de la desv. típica de huecos para disparar la entrada
    "N": (15, 60, "int"),              # nº de sesiones previas para estimar la volatilidad del hueco
    "M": (3, 12, "int"),               # nº de barras de 30min tras la apertura para salida por tiempo
    "H": (0.5, 3.0, "float"),          # múltiplo del ATR para el stop bajo el mínimo de la 1ª barra
    "atr_period": (10, 30, "int"),     # nº de barras para el ATR
}


def _session_building_blocks(df, atr_period):
    day = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = (day != day.shift(1))
    is_first_bar.iloc[0] = True

    prev_close_raw = df["close"].shift(1)
    gap_raw = df["open"] - prev_close_raw

    # True Range / ATR causal (solo usa barras pasadas y la actual)
    prev_close_tr = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_tr).abs(),
            (df["low"] - prev_close_tr).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    return day, is_first_bar, prev_close_raw, gap_raw, atr


def indicators(df, K, N, M, H, atr_period):
    day, is_first_bar, prev_close_raw, gap_raw, atr = _session_building_blocks(df, atr_period)

    # Hueco de apertura, solo definido en la primera barra de cada sesión
    gap = pd.Series(np.where(is_first_bar, gap_raw, np.nan), index=df.index)

    # Serie compacta de un valor por sesión (solo filas de 1ª barra) para medir
    # la volatilidad histórica del hueco usando exclusivamente sesiones PASADAS.
    gap_by_session = gap[is_first_bar]
    gap_std_by_session = gap_by_session.shift(1).rolling(window=N, min_periods=max(5, N // 2)).std()
    gap_std_at_first_bar = gap_std_by_session.reindex(df.index)  # NaN salvo en 1ª barra de sesión

    day_group = day.values
    df_tmp = pd.DataFrame(index=df.index)
    df_tmp["day"] = day_group
    df_tmp["gap_std_first"] = gap_std_at_first_bar
    df_tmp["atr_val"] = atr
    df_tmp["prev_close_raw"] = prev_close_raw
    df_tmp["low"] = df["low"]

    # Se difunde el valor calculado en la 1ª barra de la sesión a toda la mañana
    # (causal: la 1ª barra es cronológicamente anterior a las siguientes de ese día).
    gap_std = df_tmp.groupby("day")["gap_std_first"].transform("first")
    prev_session_close = df_tmp.groupby("day")["prev_close_raw"].transform("first")
    atr_at_open = df_tmp.groupby("day")["atr_val"].transform("first")
    first_bar_low = df_tmp.groupby("day")["low"].transform("first")

    bars_since_open = df_tmp.groupby("day").cumcount()

    stop_level = first_bar_low - H * atr_at_open
    gap_threshold = K * gap_std

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["gap_std"] = gap_std
    out["gap_threshold"] = gap_threshold
    out["atr"] = atr
    out["atr_at_open"] = atr_at_open
    out["prev_session_close"] = prev_session_close
    out["first_bar_low"] = first_bar_low
    out["stop_level"] = stop_level
    out["bars_since_open"] = bars_since_open.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, K, N, M, H, atr_period):
    ind = indicators(df, K, N, M, H, atr_period)

    is_first_bar = ind["is_first_bar"] > 0.5
    gap = ind["gap"]
    gap_threshold = ind["gap_threshold"]

    absorption = df["close"] > df["low"]

    entries = (
        is_first_bar
        & (gap < 0)
        & gap.notna()
        & gap_threshold.notna()
        & (gap.abs() > gap_threshold)
        & absorption
    )
    entries = entries.fillna(False)

    exit_gap_closed = df["close"] >= ind["prev_session_close"]
    exit_time = ind["bars_since_open"] >= M
    exit_stop = df["low"] <= ind["stop_level"]

    exits = (exit_gap_closed | exit_time | exit_stop).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits