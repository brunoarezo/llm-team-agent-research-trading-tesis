import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g": (0.1, 0.8, "float"),                 # umbral del hueco bajista, en múltiplos de ATR diario
    "gap_max_atr": (1.0, 4.0, "float"),        # hueco máximo aceptado (más allá = noticia real, se descarta)
    "rejection_frac": (0.2, 0.8, "float"),     # fracción mínima del rango de la 1ª barra que debe recuperar
    "stop_atr_mult": (0.1, 1.5, "float"),      # colchón del stop bajo el mínimo de la 1ª barra, en ATR intradía
    "atr_period": (5, 30, "int"),              # nº de periodos para ATR diario e intradía
}


def _session_features(df, atr_period, stop_atr_mult):
    """Construye, sin usar información futura, las series intermedias
    necesarias para detectar el hueco de apertura del contado europeo
    y sus niveles de objetivo/stop."""
    idx = df.index
    day_key = idx.normalize()

    # --- Nivel diario (contado 09:00-17:30 CET, un registro por día) ---
    daily_close = df["close"].groupby(day_key).last()
    daily_high = df["high"].groupby(day_key).max()
    daily_low = df["low"].groupby(day_key).min()

    prev_close_daily = daily_close.shift(1)
    tr_daily = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close_daily).abs(),
            (daily_low - prev_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr_daily.rolling(atr_period, min_periods=atr_period).mean()

    # Lo que se conoce AL ABRIR el día t es el cierre y el ATR calculados
    # con datos hasta el día t-1 (shift(1) evita usar el high/low del propio día t).
    prev_close_known = daily_close.shift(1)
    atr_daily_known = atr_daily.shift(1)

    day_series = pd.Series(day_key, index=idx)
    prev_close_map = day_series.map(prev_close_known)
    atr_daily_map = day_series.map(atr_daily_known)

    # --- Nivel intradía (velas de 15min) ---
    prev_close_bar = df["close"].shift(1)
    tr_intraday = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_bar).abs(),
            (df["low"] - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_intraday = tr_intraday.rolling(atr_period, min_periods=atr_period).mean()

    grp = df.groupby(day_key)
    is_first_bar = grp.cumcount() == 0
    is_last_bar = grp.cumcount(ascending=False) == 0

    day_first_open = grp["open"].transform("first")
    day_first_high = grp["high"].transform("first")
    day_first_low = grp["low"].transform("first")
    day_first_close = grp["close"].transform("first")

    atr_intraday_first = atr_intraday.groupby(day_key).transform("first")

    rng = day_first_high - day_first_low
    rejection = pd.Series(
        np.where(rng > 0, (day_first_close - day_first_low) / rng, np.nan),
        index=idx,
    )

    gap = day_first_open - prev_close_map
    gap_atr = gap / atr_daily_map.replace(0, np.nan)

    stop_level = day_first_low - stop_atr_mult * atr_intraday_first

    hour = idx.hour
    minute = idx.minute
    forced_close_time = (hour == 17) & (minute >= 15)
    force_exit = forced_close_time | is_last_bar

    return {
        "gap_atr": gap_atr,
        "rejection": rejection,
        "atr_daily": atr_daily_map,
        "atr_intraday": atr_intraday,
        "stop_level": stop_level,
        "prev_close": prev_close_map,
        "is_first_bar": is_first_bar,
        "force_exit": force_exit,
    }


def indicators(df, g, gap_max_atr, rejection_frac, stop_atr_mult, atr_period):
    feats = _session_features(df, atr_period, stop_atr_mult)
    out = pd.DataFrame(index=df.index)
    out["gap_atr"] = feats["gap_atr"]
    out["rejection"] = feats["rejection"]
    out["atr_daily"] = feats["atr_daily"]
    out["atr_intraday"] = feats["atr_intraday"]
    out["stop_level"] = feats["stop_level"]
    out["prev_close"] = feats["prev_close"]
    return out


def generate_signals(df, g, gap_max_atr, rejection_frac, stop_atr_mult, atr_period):
    feats = _session_features(df, atr_period, stop_atr_mult)

    gap_atr = feats["gap_atr"]
    rejection = feats["rejection"]
    atr_daily = feats["atr_daily"]
    atr_intraday_first_valid = feats["stop_level"].notna()
    stop_level = feats["stop_level"]
    prev_close = feats["prev_close"]
    is_first_bar = feats["is_first_bar"]
    force_exit = feats["force_exit"]

    valid = atr_daily.notna() & rejection.notna() & atr_intraday_first_valid

    entries = (
        is_first_bar
        & valid
        & (gap_atr < -g)
        & (gap_atr > -gap_max_atr)
        & (rejection > rejection_frac)
    )
    entries = entries.fillna(False).astype(bool)

    target_hit = df["close"] >= prev_close
    stop_hit = df["close"] < stop_level

    exits = (target_hit | stop_hit | force_exit) & prev_close.notna()
    exits = exits.fillna(False).astype(bool)

    return entries, exits