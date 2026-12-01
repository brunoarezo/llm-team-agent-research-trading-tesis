import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (20, 80, "int"),
    "k_atr": (0.2, 3.0, "float"),
    "max_rango_atr": (3.0, 20.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def _weekly_refs(df):
    """
    Construye, para cada barra de 4h, los valores de la SEMANA PREVIA
    (cierre, cierre de dos semanas atrás, máximo y mínimo) sin usar
    información futura: cada bloque semanal solo se incorpora una vez
    que esa semana terminó, y se propaga constante a lo largo de la
    semana siguiente hasta que haya una semana nueva completa.
    """
    week_id = df.index.to_period("W-FRI")
    week_id_s = pd.Series(week_id, index=df.index)

    close_by_week = df["close"].groupby(week_id_s).last()
    high_by_week = df["high"].groupby(week_id_s).max()
    low_by_week = df["low"].groupby(week_id_s).min()

    prev_close = close_by_week.shift(1)
    prev2_close = close_by_week.shift(2)
    prev_high = high_by_week.shift(1)
    prev_low = low_by_week.shift(1)

    prev_week_close = week_id_s.map(prev_close)
    prev2_week_close = week_id_s.map(prev2_close)
    prev_week_high = week_id_s.map(prev_high)
    prev_week_low = week_id_s.map(prev_low)

    is_first_bar_of_week = (week_id_s != week_id_s.shift(1)).astype(bool)
    is_first_bar_of_week.iloc[0] = False  # la primera barra del histórico no tiene semana previa completa

    return prev_week_close, prev2_week_close, prev_week_high, prev_week_low, is_first_bar_of_week


def indicators(df, n_ma, k_atr, max_rango_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    prev_week_close, prev2_week_close, prev_week_high, prev_week_low, is_first_bar_of_week = _weekly_refs(df)

    weekly_range = prev_week_high - prev_week_low
    weekly_return_neg = prev_week_close - prev2_week_close  # negativo => semana previa bajista
    distance_atr = (ma - close) / atr14.replace(0, np.nan)  # cuántos ATR por debajo de la media está el precio
    weekly_range_atr = weekly_range / atr14.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr14": atr14,
            "prev_week_close": prev_week_close,
            "prev2_week_close": prev2_week_close,
            "prev_week_high": prev_week_high,
            "prev_week_low": prev_week_low,
            "weekly_return_neg": weekly_return_neg,
            "distance_atr": distance_atr,
            "weekly_range_atr": weekly_range_atr,
            "is_first_bar_of_week": is_first_bar_of_week.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_atr, max_rango_atr, hold_bars):
    ind = indicators(df, n_ma, k_atr, max_rango_atr, hold_bars)
    close = df["close"]

    is_first_bar_of_week = ind["is_first_bar_of_week"].astype(bool)

    cond_a = ind["weekly_return_neg"] < 0  # cierre semanal previo por debajo del anterior a ese
    cond_b = ind["distance_atr"] >= k_atr  # precio por debajo de la media en al menos k_atr ATR
    cond_c = ind["weekly_range_atr"] <= max_rango_atr  # rango de la semana previa acotado (no fue pánico de ruptura)

    valid = cond_a & cond_b & cond_c
    valid = valid.fillna(False)

    entries = (is_first_bar_of_week & valid).fillna(False)

    # --- Salidas ---
    # (1) cierre por encima de la media móvil larga
    exit_ma = (close > ind["ma"]).fillna(False)

    # (2) stop: cierre por debajo del mínimo de la semana previa menos 0.5 ATR
    stop_level = ind["prev_week_low"] - 0.5 * ind["atr14"]
    exit_stop = (close < stop_level).fillna(False)

    # (3) tiempo máximo en la posición (hold_bars barras desde la última entrada)
    bar_idx = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    last_entry_idx = bar_idx.where(entries).ffill()
    bars_since_entry = bar_idx - last_entry_idx
    exit_time = (bars_since_entry >= hold_bars).fillna(False)

    exits = (exit_ma | exit_stop | exit_time).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits