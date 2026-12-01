import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),     # N: dias para el ATR diario
    "c1": (0.05, 1.5, "float"),       # multiplo MINIMO de ATR% exigido al hueco bajista
    "c2": (1.0, 4.0, "float"),        # multiplo MAXIMO de ATR% permitido al hueco bajista
    "rec_frac": (0.0, 0.6, "float"),  # fraccion minima de recuperacion dentro de la 1a barra
}


def _daily_reference(df, atr_period):
    """Cierre del dia anterior y ATR(N) diario, ambos conocidos ANTES de que
    abra la sesion del dia en curso (por eso el shift(1))."""
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    daily = daily.dropna(subset=["close"])

    prev_close_daily = daily["close"].shift(1)

    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close_daily).abs(),
            (daily["low"] - prev_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()

    # En la apertura del dia d solo se puede usar el ATR calculado hasta el
    # cierre de d-1 -> se desplaza una posicion mas.
    atr_for_open = atr_daily.shift(1)
    return prev_close_daily, atr_for_open


def _session_frame(df, atr_period):
    idx = df.index
    day = df.index.normalize()
    gkey = pd.Series(day.values, index=idx)

    prev_close_daily, atr_for_open = _daily_reference(df, atr_period)
    prev_close = pd.Series(day.map(prev_close_daily), index=idx)
    atr = pd.Series(day.map(atr_for_open), index=idx)

    is_first = pd.Series(~day.duplicated(keep="first"), index=idx)
    is_last = pd.Series(~day.duplicated(keep="last"), index=idx)

    first_bar_open = df.groupby(gkey)["open"].transform("first")
    first_bar_low = df.groupby(gkey)["low"].transform("first")

    atr_frac = atr / prev_close
    gap = first_bar_open / prev_close - 1.0

    out = pd.DataFrame(index=idx)
    out["prev_close"] = prev_close
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["gap"] = gap
    out["first_bar_open"] = first_bar_open
    out["first_bar_low"] = first_bar_low
    out["is_first"] = is_first
    out["is_last"] = is_last
    return out


def indicators(df, atr_period, c1, c2, rec_frac):
    s = _session_frame(df, atr_period)

    # c1/c2 delimitan la banda de huecos bajistas "moderados"; se ordenan con
    # max/min para que la banda nunca quede vacia sin importar que parametro
    # sea mayor, evitando una condicion siempre-falsa.
    lo_mult = np.minimum(c1, c2)
    hi_mult = np.maximum(c1, c2)
    low_bound = -hi_mult * s["atr_frac"]
    high_bound = -lo_mult * s["atr_frac"]

    recovery = df["close"] - df["low"]
    bar_range = df["high"] - df["low"]
    recovery_frac = np.where(bar_range > 0, recovery / bar_range, 1.0)
    recovery_frac = pd.Series(recovery_frac, index=df.index)

    out = s.copy()
    out["low_bound"] = low_bound
    out["high_bound"] = high_bound
    out["recovery"] = recovery
    out["bar_range"] = bar_range
    out["recovery_frac"] = recovery_frac
    out["rec_threshold"] = rec_frac
    return out


def generate_signals(df, atr_period, c1, c2, rec_frac):
    ind = indicators(df, atr_period, c1, c2, rec_frac)

    gap_ok = (ind["gap"] >= ind["low_bound"]) & (ind["gap"] <= ind["high_bound"])
    recovery_ok = (df["close"] - df["low"]) >= rec_frac * (df["high"] - df["low"])

    entries = ind["is_first"] & gap_ok & recovery_ok
    entries = entries.fillna(False)

    gap_filled = df["high"] >= ind["prev_close"]
    stop = df["low"] < ind["first_bar_low"]
    session_end = ind["is_last"]

    exits = gap_filled | stop | session_end
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)