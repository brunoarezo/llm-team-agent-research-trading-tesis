import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback_days": (5, 20, "int"),
    "entry_z": (0.0, 1.0, "float"),
    "exit_z": (-1.0, 0.0, "float"),
}


def _compute_z_on(df, lookback_days):
    """
    Calcula, para cada barra, el z-score del retorno nocturno acumulado
    (z_on), usando solo información disponible antes de la barra actual.
    """
    idx = df.index
    dates = pd.Series(pd.DatetimeIndex(idx).normalize(), index=idx)

    # True en la primera barra de cada día hábil
    is_first_of_day = dates.ne(dates.shift(1))
    is_first_of_day.iloc[0] = True

    # Close de la última barra del día hábil anterior, propagado durante
    # todo el día siguiente (dato ya cerrado y conocido al abrir el día).
    prev_close_at_first_bar = df["close"].shift(1).where(is_first_of_day)
    prev_day_last_close = prev_close_at_first_bar.ffill()

    # Retorno nocturno: solo tiene sentido/valor en la primera barra de cada día
    open_ = df["open"]
    night_ret_raw = np.log(open_ / prev_day_last_close)
    night_ret_at_open = night_ret_raw.where(is_first_of_day)

    # Serie diaria (una observación por día) de retornos nocturnos
    night_ret_daily = night_ret_at_open.dropna()

    # Suma y desviación de los últimos `lookback_days` retornos nocturnos,
    # desplazada un día para que, al evaluar el día t, solo se usen datos
    # cerrados hasta el cierre del día t-1 (sin usar el retorno nocturno
    # del propio día t).
    sum_roll = night_ret_daily.rolling(lookback_days).sum().shift(1)
    std_roll = night_ret_daily.rolling(lookback_days).std().shift(1)

    denom = std_roll * math.sqrt(lookback_days)
    z_daily = sum_roll / denom.replace(0.0, np.nan)

    # Reexpandir a la frecuencia de 4h: el valor se fija en la primera
    # barra de cada día y se mantiene (ffill, causal) durante toda la
    # sesión de ese día hasta que llega el siguiente valor diario.
    z_daily_full = z_daily.reindex(idx)
    z_on = z_daily_full.where(is_first_of_day).ffill()

    return z_on, is_first_of_day, night_ret_at_open


def indicators(df, lookback_days, entry_z, exit_z):
    z_on, is_first_of_day, night_ret_at_open = _compute_z_on(df, lookback_days)
    out = pd.DataFrame(index=df.index)
    out["night_return"] = night_ret_at_open
    out["z_on"] = z_on
    out["is_first_of_day"] = is_first_of_day.astype(float)
    return out


def generate_signals(df, lookback_days, entry_z, exit_z):
    z_on, is_first_of_day, _ = _compute_z_on(df, lookback_days)

    entries = is_first_of_day & (z_on > entry_z)
    exits = z_on < exit_z

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits