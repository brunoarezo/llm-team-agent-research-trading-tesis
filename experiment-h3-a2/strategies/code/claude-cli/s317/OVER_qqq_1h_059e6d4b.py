import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "umbral_caida": (0.01, 0.10, "float"),
}


def _session_pieces(df):
    """Construye, sin usar información futura, las piezas base:
    - day_key: fecha (día calendario) de cada barra
    - day_open: primer 'open' del día en curso (conocido desde la 1a barra del día)
    - sma_daily_prior: SMA de cierres diarios calculada SOLO con días
      estrictamente anteriores al día en curso (shift(1) a nivel diario),
      por lo que su valor es idéntico para todas las barras de un mismo día
      y ya era conocido antes de que ese día empezara.
    """
    day_key = df.index.normalize()

    # Apertura de la sesión en curso: el primer 'open' del grupo-día.
    # Es seguro: el primer valor de un día siempre está en el pasado o
    # es la barra actual, nunca proviene de barras futuras del mismo día.
    day_open = pd.Series(df["open"].values, index=df.index).groupby(day_key).transform("first")

    return day_key, day_open


def indicators(df, ma_n, umbral_caida):
    day_key, day_open = _session_pieces(df)

    # Serie diaria de cierres (una fila por día, el cierre real de ese día).
    daily_close = df["close"].groupby(day_key).last()

    # SMA sobre cierres diarios, usando solo días completos.
    daily_sma = daily_close.rolling(ma_n, min_periods=ma_n).mean()

    # Desplazamos un día: el valor asignado al día D depende únicamente
    # de días < D, por lo que ya estaba disponible ANTES de que el día D
    # comenzara (válido para todas sus barras, incluida la primera).
    daily_sma_prior = daily_sma.shift(1)

    # Mapeamos el valor diario (ya desplazado) de vuelta a cada barra horaria.
    sma_close_daily = day_key.to_series(index=df.index).map(daily_sma_prior)
    sma_close_daily = pd.Series(sma_close_daily.values, index=df.index)

    # Retorno de la sesión en curso hasta la barra actual (solo usa el
    # 'open' inicial del día -pasado- y el 'close' de la barra actual).
    session_return = df["close"] / day_open - 1.0

    # Barra final de la sesión regular: se determina exclusivamente por el
    # reloj de la propia barra (hora de cierre de mercado), nunca comparando
    # con la marca de tiempo de la barra siguiente.
    is_last_bar_of_day = (df.index.hour >= 15).astype(float)
    is_last_bar_of_day = pd.Series(is_last_bar_of_day, index=df.index)

    above_sma = (df["close"] > sma_close_daily).astype(float)
    above_sma = above_sma.where(sma_close_daily.notna(), other=np.nan)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["session_return"] = session_return
    out["sma_close_daily"] = sma_close_daily
    out["above_sma"] = above_sma
    out["is_last_bar_of_day"] = is_last_bar_of_day
    return out


def generate_signals(df, ma_n, umbral_caida):
    ind = indicators(df, ma_n, umbral_caida)

    is_last_bar = ind["is_last_bar_of_day"] > 0.5
    trend_ok = ind["above_sma"] > 0.5
    no_crash = ind["session_return"] >= -umbral_caida

    entries = (is_last_bar & trend_ok & no_crash).fillna(False)

    # Salida incondicional: cerrar en el cierre de la barra siguiente
    # (primera barra de la sesión próxima). Usa shift(1), es decir,
    # información PASADA (la entrada de la barra anterior), nunca futura.
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits