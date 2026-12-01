import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (20, 60, "int"),
    "z_threshold": (0.6, 2.0, "float"),
    "volume_window": (10, 40, "int"),
    "volume_mult": (1.0, 2.0, "float"),
    "recovery_frac": (0.3, 0.9, "float"),
}


def _daily_cum_return(df):
    # Retorno acumulado intradía desde el primer close disponible de cada
    # día natural hasta la barra actual. Solo usa datos ya conocidos
    # (el primer valor del día es siempre anterior o igual a la barra actual).
    day_key = df.index.normalize()
    first_close = df.groupby(day_key)["close"].transform("first")
    return df["close"] / first_close - 1.0


def _volume_ratio(df, volume_window):
    # Media móvil del volumen restringida a la misma hora del día
    # (mismo "horario"), usando solo barras estrictamente anteriores
    # (shift dentro del grupo) para no incluir la barra actual en su
    # propio promedio.
    hour_key = df.index.hour
    min_p = max(3, volume_window // 3)

    def _roll(x):
        return x.rolling(volume_window, min_periods=min_p).mean().shift(1)

    vol_avg_same_hour = df.groupby(hour_key)["volume"].transform(_roll)
    ratio = df["volume"] / vol_avg_same_hour
    return ratio, vol_avg_same_hour


def indicators(df, vol_window, z_threshold, volume_window, volume_mult, recovery_frac):
    daily_cum_return = _daily_cum_return(df)

    window_bars = int(vol_window) * 24
    min_p = max(10, window_bars // 4)
    daily_ret_std = daily_cum_return.rolling(window_bars, min_periods=min_p).std()

    z_score = daily_cum_return / daily_ret_std.replace(0.0, np.nan)

    volume_ratio, volume_avg_same_hour = _volume_ratio(df, int(volume_window))

    entry_hour = df.index.hour
    entry_window = pd.Series(
        np.isin(entry_hour, [17, 18, 19, 20]), index=df.index
    ).astype(int)

    extreme_move = (
        entry_window.astype(bool)
        & (daily_cum_return < 0)
        & (z_score < -z_threshold)
        & (volume_ratio > volume_mult)
    )

    # Precio objetivo de recuperación: solo definido en barras de entrada
    # potencial (se usa también en generate_signals para las salidas).
    day_open_at_entry = df["close"] / (1.0 + daily_cum_return)
    adverse_disp = (day_open_at_entry - df["close"]).where(extreme_move)
    target_price = (df["close"] + recovery_frac * adverse_disp).where(extreme_move)

    out = pd.DataFrame(index=df.index)
    out["daily_cum_return"] = daily_cum_return
    out["daily_ret_std"] = daily_ret_std
    out["z_score"] = z_score
    out["volume_ratio"] = volume_ratio
    out["volume_avg_same_hour"] = volume_avg_same_hour
    out["entry_window"] = entry_window
    out["adverse_disp"] = adverse_disp
    out["target_price"] = target_price
    return out


def generate_signals(df, vol_window, z_threshold, volume_window, volume_mult, recovery_frac):
    ind = indicators(df, vol_window, z_threshold, volume_window, volume_mult, recovery_frac)

    entries = (
        (ind["entry_window"] == 1)
        & (ind["daily_cum_return"] < 0)
        & (ind["z_score"] < -z_threshold)
        & (ind["volume_ratio"] > volume_mult)
    ).fillna(False)

    hold_bars = 6  # ~ cierre de la sesión asiática siguiente en velas de 1h (fijo)

    # Salida por tiempo: exactamente hold_bars barras después de cada entrada.
    exit_time = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el precio recupera recovery_frac del desplazamiento
    # adverso registrado en la barra de entrada. target_price solo existe en
    # barras de entrada; se propaga hacia adelante como mucho hold_bars
    # barras (vida máxima de la posición) sin usar información futura.
    target_price_ff = ind["target_price"].ffill(limit=hold_bars)
    still_valid = ind["target_price"].notna().shift(1).fillna(False)
    valid_target = target_price_ff.notna()

    recovery_exit = (df["close"] >= target_price_ff) & valid_target

    exits = (exit_time | recovery_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits