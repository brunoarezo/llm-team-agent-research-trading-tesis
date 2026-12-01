import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),          # multiplicador del rango asiático de referencia
    "atr_window": (10, 40, "int"),     # dias para el rango asiatico promedio (referencia ~20)
    "vol_window": (10, 40, "int"),     # dias para la mediana de volumen asiatico (referencia ~20)
    "hold_hours": (2, 6, "int"),       # horas de sesion europea antes de salida por tiempo (referencia 4)
}


def _session_stats(df, atr_window, vol_window):
    """
    Agrega, por dia calendario D, la informacion de la sesion asiatica
    (00:00-06:00 UTC) y del cierre de las 23:00 del dia previo. Todo lo
    que se usa para decidir en la barra de las 07:00 de D esta disponible
    a mas tardar al cierre de la barra de las 06:00 de D, es decir, sin
    mirar el futuro respecto de esa decision.
    """
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    work = pd.DataFrame(
        {
            "day": day,
            "hour": hour,
            "close": df["close"].to_numpy(),
            "high": df["high"].to_numpy(),
            "low": df["low"].to_numpy(),
            "volume": df["volume"].to_numpy(),
        },
        index=idx,
    )

    all_days = pd.DatetimeIndex(sorted(day.unique()))

    asia_mask = work["hour"].between(0, 5)
    asia_high = work.loc[asia_mask].groupby("day")["high"].max().reindex(all_days)
    asia_low = work.loc[asia_mask].groupby("day")["low"].min().reindex(all_days)
    asia_vol = work.loc[asia_mask].groupby("day")["volume"].sum().reindex(all_days)

    close_06 = work.loc[work["hour"] == 6].groupby("day")["close"].last().reindex(all_days)
    close_23 = work.loc[work["hour"] == 23].groupby("day")["close"].last().reindex(all_days)

    # close(23:00) del dia previo, alineado al dia D de la sesion asiatica siguiente
    prev_close_23 = close_23.shift(1)

    # rango verdadero de la sesion asiatica (incluye el gap contra el cierre previo)
    session_high = pd.concat([asia_high, prev_close_23], axis=1).max(axis=1)
    session_low = pd.concat([asia_low, prev_close_23], axis=1).min(axis=1)
    session_range = session_high - session_low

    asia_move = close_06 - prev_close_23

    # referencias calculadas SOLO con sesiones ya cerradas: se excluye el dia
    # D en curso desplazando un dia antes de promediar/medianar
    atr_ref = session_range.shift(1).rolling(atr_window, min_periods=atr_window).mean()
    vol_median = asia_vol.shift(1).rolling(vol_window, min_periods=vol_window).median()

    stats = pd.DataFrame(
        {
            "prev_close_23": prev_close_23,
            "asia_move": asia_move,
            "asia_vol": asia_vol,
            "atr_ref": atr_ref,
            "vol_median": vol_median,
        },
        index=all_days,
    )
    return stats, day


def indicators(df, k, atr_window, vol_window, hold_hours):
    stats, day = _session_stats(df, atr_window, vol_window)

    prev_close_23 = stats["prev_close_23"].reindex(day).to_numpy()
    asia_move = stats["asia_move"].reindex(day).to_numpy()
    asia_vol = stats["asia_vol"].reindex(day).to_numpy()
    atr_ref = stats["atr_ref"].reindex(day).to_numpy()
    vol_median = stats["vol_median"].reindex(day).to_numpy()

    out = pd.DataFrame(
        {
            "prev_close_23": prev_close_23,
            "asia_move": asia_move,
            "asia_vol": asia_vol,
            "atr_ref": atr_ref,
            "vol_median": vol_median,
            "entry_threshold": -k * atr_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_window, vol_window, hold_hours):
    stats, day = _session_stats(df, atr_window, vol_window)

    hour = df.index.hour

    prev_close_23 = stats["prev_close_23"].reindex(day).to_numpy()
    asia_move = stats["asia_move"].reindex(day).to_numpy()
    asia_vol = stats["asia_vol"].reindex(day).to_numpy()
    atr_ref = stats["atr_ref"].reindex(day).to_numpy()
    vol_median = stats["vol_median"].reindex(day).to_numpy()

    valid = (
        ~np.isnan(asia_move)
        & ~np.isnan(atr_ref)
        & ~np.isnan(asia_vol)
        & ~np.isnan(vol_median)
    )

    move_condition = asia_move < (-k * atr_ref)
    volume_condition = asia_vol < vol_median

    entries = pd.Series(
        (hour == 7) & valid & move_condition & volume_condition,
        index=df.index,
    )

    exit_hour = 7 + hold_hours  # p.ej. hold_hours=4 -> cierre de la barra de las 11:00

    close = df["close"].to_numpy()
    recovered = ~np.isnan(prev_close_23) & (close >= prev_close_23)

    exit_time = hour == exit_hour
    exit_recovery = (hour > 7) & (hour < 23) & recovered
    exit_forced_eod = hour == 23  # stop por tiempo: nada sobrevive mas alla del mismo dia

    exits = pd.Series(exit_time | exit_recovery | exit_forced_eod, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits