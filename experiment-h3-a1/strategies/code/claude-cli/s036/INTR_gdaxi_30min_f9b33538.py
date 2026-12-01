import numpy as np
import pandas as pd

PARAM_SPACE = {
    "or_bars": (2, 4, "int"),
    "vol_k": (1.0, 3.0, "float"),
    "vol_n": (5, 30, "int"),
    "upper_frac": (0.4, 0.9, "float"),
    "exit_h": (13.0, 16.5, "float"),
}

_SESSION_OPEN_MINUTES = 7 * 60  # 07:00 UTC, apertura de contado europea


def _session_context(df, or_bars):
    """Construye, sin usar información futura, el contexto de sesión:
    - rank: posición de la barra dentro de la sesión del día (0 = primera
      barra desde las 07:00 UTC), NaN fuera de sesión.
    - or_high/or_low/or_close/or_vol: agregados del rango de apertura
      (primeras `or_bars` barras de la sesión), visibles SOLO desde la barra
      en la que el rango ya está cerrado (rank >= or_bars) en adelante.
    - prev_close: cierre de la sesión anterior (dato ya conocido en
      cualquier barra del día actual).
    """
    idx = df.index
    minutes = idx.hour * 60 + idx.minute
    day = idx.normalize()
    day_series = pd.Series(day, index=idx)

    in_session = minutes >= _SESSION_OPEN_MINUTES
    session_positions = idx[in_session]

    session_frame = pd.DataFrame({"day": day[in_session]}, index=session_positions)
    session_frame["rank"] = session_frame.groupby("day").cumcount()

    rank_full = pd.Series(np.nan, index=idx)
    rank_full.loc[session_positions] = session_frame["rank"].values

    or_mask = (rank_full >= 0) & (rank_full <= or_bars - 1)
    or_mask = or_mask.fillna(False)
    or_positions = idx[or_mask]
    or_day_vals = day[or_mask]

    or_agg_high = df.loc[or_positions, "high"].groupby(or_day_vals).max()
    or_agg_low = df.loc[or_positions, "low"].groupby(or_day_vals).min()
    or_agg_vol = df.loc[or_positions, "volume"].groupby(or_day_vals).sum()
    or_agg_close = df.loc[or_positions, "close"].groupby(or_day_vals).last()

    # Cierre de la sesión anterior: solo depende de días estrictamente
    # anteriores, disponible en cualquier barra del día actual.
    daily_close = df.groupby(day)["close"].last()
    prev_daily_close = daily_close.shift(1)
    prev_close_full = day_series.map(prev_daily_close)

    # El rango de apertura de un día solo puede "revelarse" a partir de la
    # barra en que ya cerró (rank >= or_bars); antes de eso, NaN.
    revealed = rank_full >= or_bars
    or_high_full = day_series.map(or_agg_high).where(revealed)
    or_low_full = day_series.map(or_agg_low).where(revealed)
    or_vol_full = day_series.map(or_agg_vol).where(revealed)
    or_close_full = day_series.map(or_agg_close).where(revealed)

    return {
        "day": day_series,
        "rank": rank_full,
        "minutes": pd.Series(minutes, index=idx),
        "or_high": or_high_full,
        "or_low": or_low_full,
        "or_vol": or_vol_full,
        "or_close": or_close_full,
        "prev_close": prev_close_full,
        "or_agg_vol": or_agg_vol,
    }


def indicators(df, or_bars, vol_k, vol_n, upper_frac, exit_h):
    ctx = _session_context(df, or_bars)

    # Mediana histórica del volumen del rango de apertura, usando solo
    # días ESTRICTAMENTE anteriores (shift(1)) sobre la misma ventana
    # horaria (07:00 -> 07:00+or_bars*30min).
    vol_median_daily = ctx["or_agg_vol"].rolling(vol_n, min_periods=1).median().shift(1)
    vol_median_full = ctx["day"].map(vol_median_daily).where(ctx["rank"] >= or_bars)

    or_range = ctx["or_high"] - ctx["or_low"]
    or_position = (ctx["or_close"] - ctx["or_low"]) / or_range.replace(0.0, np.nan)

    exit_target_minutes = round(exit_h * 2) * 30.0

    out = pd.DataFrame(index=df.index)
    out["session_rank"] = ctx["rank"]
    out["or_high"] = ctx["or_high"]
    out["or_low"] = ctx["or_low"]
    out["or_close"] = ctx["or_close"]
    out["or_range"] = or_range
    out["or_close_position"] = or_position
    out["or_volume"] = ctx["or_vol"]
    out["or_volume_median_ref"] = vol_median_full
    out["prev_session_close"] = ctx["prev_close"]
    out["minutes_since_midnight"] = ctx["minutes"]
    out["exit_target_minutes"] = exit_target_minutes
    return out


def generate_signals(df, or_bars, vol_k, vol_n, upper_frac, exit_h):
    ind = indicators(df, or_bars, vol_k, vol_n, upper_frac, exit_h)
    ctx_rank = ind["session_rank"]

    is_entry_bar = ctx_rank == or_bars

    range_ok = ind["or_close_position"] >= upper_frac
    volume_ok = ind["or_volume"] >= (vol_k * ind["or_volume_median_ref"])
    bias_ok = ind["or_close"] > ind["prev_session_close"]

    entries = is_entry_bar & range_ok & volume_ok & bias_ok
    entries = entries.fillna(False)

    is_exit_time = ind["minutes_since_midnight"] == ind["exit_target_minutes"]
    is_invalidated = (ctx_rank > or_bars) & (df["close"] < ind["or_low"])

    exits = is_exit_time | is_invalidated
    exits = exits.fillna(False)

    return entries, exits