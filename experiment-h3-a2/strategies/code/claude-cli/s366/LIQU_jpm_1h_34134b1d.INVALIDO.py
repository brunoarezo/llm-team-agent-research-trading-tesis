import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 60, "int"),            # barras pasadas para la vol. de retornos horarios
    "gap_k": (0.2, 3.0, "float"),   # múltiplo de la vol. que define un gap "significativo"
    "recover_k": (0.0, 1.0, "float"),  # fracción del gap que debe recuperarse en la 1ª barra
    "target_frac": (0.90, 1.10, "float"),  # nivel relativo al cierre previo para salida anticipada
}


def _session_components(df, n):
    """Componentes continuos reutilizados por indicators() y generate_signals()."""
    day = pd.Series(df.index.date, index=df.index)

    # retornos de barra y su desviación típica usando SOLO barras pasadas (shift(1) evita
    # usar el retorno de la propia barra en curso y no requiere freq, es un shift posicional)
    bar_returns = df["close"].pct_change()
    vol = bar_returns.shift(1).rolling(n, min_periods=n).std()

    # cierre de la sesión anterior: se agrega por día (índice genérico de fechas, no
    # DatetimeIndex con freq) y se desplaza posicionalmente -> sin NullFrequencyError
    daily_close = df.groupby(day)["close"].last()
    prev_close_by_day = daily_close.shift(1)
    prev_close = day.map(prev_close_by_day)
    prev_close = pd.Series(prev_close.values, index=df.index)

    rank_from_start = df.groupby(day).cumcount()
    rank_from_end = df.groupby(day).cumcount(ascending=False)
    is_first_bar = rank_from_start == 0
    is_last_bar = rank_from_end == 0

    first_bar_open = day.map(df.groupby(day)["open"].first())
    first_bar_open = pd.Series(first_bar_open.values, index=df.index)

    gap = first_bar_open - prev_close
    gap_on_first_bar = gap.where(is_first_bar)

    return {
        "day": day,
        "vol": vol,
        "prev_close": prev_close,
        "is_first_bar": is_first_bar,
        "is_last_bar": is_last_bar,
        "gap": gap_on_first_bar,
    }


def indicators(df, n, gap_k, recover_k, target_frac):
    comp = _session_components(df, n)
    vol = comp["vol"]
    prev_close = comp["prev_close"]
    gap = comp["gap"]
    is_first_bar = comp["is_first_bar"]
    is_last_bar = comp["is_last_bar"]

    threshold = gap_k * vol
    body = df["close"] - df["open"]
    recover_amt = recover_k * gap.abs()
    exit_level = target_frac * prev_close

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["vol"] = vol
    out["threshold"] = threshold
    out["body"] = body
    out["recover_amt"] = recover_amt
    out["prev_close"] = prev_close
    out["exit_level"] = exit_level
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, n, gap_k, recover_k, target_frac):
    ind = indicators(df, n, gap_k, recover_k, target_frac)

    is_first_bar = ind["is_first_bar"] == 1.0
    is_last_bar = ind["is_last_bar"] == 1.0

    gap_down_significant = ind["gap"] < -ind["threshold"]
    body_bullish = ind["body"] > 0
    recovered_enough = ind["body"] >= ind["recover_amt"]

    entries = is_first_bar & gap_down_significant & body_bullish & recovered_enough
    entries = entries.fillna(False)

    price_reached_target = df["high"] >= ind["exit_level"]
    exits = is_last_bar | price_reached_target
    exits = exits.fillna(False)

    return entries, exits