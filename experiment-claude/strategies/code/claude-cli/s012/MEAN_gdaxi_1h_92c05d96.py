import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.1, 1.5, "float"),
    "vol_lookback": (10, 40, "int"),
    "regime_ma": (50, 300, "int"),
    "absorption_frac": (0.2, 0.8, "float"),
}


def _daily_sessions(df, vol_lookback, regime_ma):
    """Agrega las barras horarias en variables por sesión de contado
    (09:00-17:00 Fráncfort), usando solo información ya cerrada."""
    hours = df.index.hour
    day = df.index.normalize()

    mask_0900 = hours == 9
    mask_1700 = hours == 17
    mask_session = (hours >= 9) & (hours <= 17)

    open_0900 = df["open"].where(mask_0900).groupby(day).first()
    high_0900 = df["high"].where(mask_0900).groupby(day).first()
    low_0900 = df["low"].where(mask_0900).groupby(day).first()
    close_0900 = df["close"].where(mask_0900).groupby(day).first()

    close_1700 = df["close"].where(mask_1700).groupby(day).first()

    high_session = df["high"].where(mask_session).groupby(day).max()
    low_session = df["low"].where(mask_session).groupby(day).min()

    daily = pd.DataFrame({
        "open_0900": open_0900,
        "high_0900": high_0900,
        "low_0900": low_0900,
        "close_0900": close_0900,
        "close_1700": close_1700,
        "high_session": high_session,
        "low_session": low_session,
    }).sort_index()

    # C: cierre de contado del dia anterior (d-1), ancla de convergencia
    daily["prev_close"] = daily["close_1700"].shift(1)

    # True range de la sesion de contado del propio dia (solo se conoce al
    # cerrar ese dia): se usa desplazado un dia antes de promediar, para
    # que la mediana solo incluya sesiones YA CERRADAS respecto al dia d.
    tr = pd.concat([
        daily["high_session"] - daily["low_session"],
        (daily["high_session"] - daily["prev_close"]).abs(),
        (daily["low_session"] - daily["prev_close"]).abs(),
    ], axis=1).max(axis=1)
    daily["median_tr"] = tr.shift(1).rolling(vol_lookback, min_periods=vol_lookback).median()

    # Gap nocturno normalizado por el rango verdadero tipico reciente
    daily["gap_norm"] = (daily["open_0900"] - daily["prev_close"]) / daily["median_tr"]

    # Regimen: SMA de 200 barras horarias evaluada en el propio cierre de 17:00
    sma_hourly = df["close"].rolling(regime_ma, min_periods=regime_ma).mean()
    sma_1700 = sma_hourly.where(mask_1700).groupby(day).first()
    daily["sma_1700"] = sma_1700
    daily["regime_margin"] = daily["close_1700"] - daily["sma_1700"]
    # Ese estado pertenece al dia d-1: se traslada un dia para usarlo en d
    daily["regime_ok_prev"] = (daily["regime_margin"] > 0).shift(1)

    # Absorcion intrabarra en la propia vela de las 09:00
    rng_0900 = daily["high_0900"] - daily["low_0900"]
    daily["absorption_ratio"] = (daily["close_0900"] - daily["low_0900"]) / rng_0900.replace(0, np.nan)

    return daily


def indicators(df, k, vol_lookback, regime_ma, absorption_frac):
    daily = _daily_sessions(df, vol_lookback, regime_ma)
    day_series = pd.Series(df.index.normalize(), index=df.index)
    hours = df.index.hour
    post_decision = hours >= 10  # valores ya conocidos en el momento de decidir

    def broadcast(col):
        s = day_series.map(daily[col])
        return s.where(post_decision)

    out = pd.DataFrame(index=df.index)
    out["gap_norm"] = broadcast("gap_norm")
    out["median_tr"] = broadcast("median_tr")
    out["absorption_ratio"] = broadcast("absorption_ratio")
    out["regime_margin"] = day_series.map(daily["regime_margin"].shift(1)).where(post_decision)
    out["prev_close"] = broadcast("prev_close")
    out["low_0900"] = broadcast("low_0900")
    # margenes respecto a los umbrales, para verificar sensibilidad a k y absorption_frac
    out["gap_margin_vs_k"] = out["gap_norm"] + k
    out["absorption_margin"] = out["absorption_ratio"] - absorption_frac
    return out


def generate_signals(df, k, vol_lookback, regime_ma, absorption_frac):
    daily = _daily_sessions(df, vol_lookback, regime_ma)

    entry_day = (
        (daily["gap_norm"] < -k)
        & daily["regime_ok_prev"].fillna(False)
        & ((daily["absorption_ratio"] > absorption_frac).fillna(False))
    )

    hours = df.index.hour
    day_series = pd.Series(df.index.normalize(), index=df.index)

    entries = pd.Series(False, index=df.index)
    mask_1000 = hours == 10
    entries.loc[mask_1000] = day_series[mask_1000].map(entry_day).fillna(False)

    target_full = day_series.map(daily["prev_close"])
    stop_full = day_series.map(daily["low_0900"])

    mask_exit_window = (hours >= 10) & (hours <= 16)
    target_hit = mask_exit_window & (df["high"] >= target_full)
    stop_hit = mask_exit_window & (df["low"] <= stop_full)
    time_exit = hours == 17

    exits = (target_hit.fillna(False) | stop_hit.fillna(False) | time_exit)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits