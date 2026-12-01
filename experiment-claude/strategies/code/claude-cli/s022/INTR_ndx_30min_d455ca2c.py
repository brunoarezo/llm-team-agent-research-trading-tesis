import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral": (0.05, 0.30, "float"),   # caida minima intradia (en % , ej. 0.15 = -0.15%)
    "n_dias": (20, 120, "int"),        # ventana de dias para el cuartil de retornos de sesion
    "cuartil": (0.10, 0.40, "float"),  # nivel de cuartil inferior (ej. 0.25 = cuartil inferior)
}


def indicators(df, umbral, n_dias, cuartil):
    idx = df.index

    hora_apertura = pd.Timestamp("09:30").time()
    hora_cierre_barra = pd.Timestamp("15:30").time()  # ultima barra de 30min de la sesion RTH

    # Flags de horario: dependen solo del reloj de la barra actual (informacion de
    # calendario conocida de antemano, no de barras futuras).
    is_first_rth_bar = pd.Series(idx.time == hora_apertura, index=idx)
    is_last_rth_bar = pd.Series(idx.time == hora_cierre_barra, index=idx)

    day = idx.normalize()

    # Close de apertura de sesion, propagado hacia adelante SOLO dentro del mismo dia
    # (ffill usa unicamente barras pasadas del propio dia, nunca futuras).
    first_close = df["close"].where(is_first_rth_bar)
    first_close = first_close.groupby(day).ffill()

    # Retorno intradia acumulado hasta la barra actual (causal, usa close actual y
    # el close de apertura ya conocido).
    intraday_return = df["close"] / first_close - 1.0

    # Serie diaria del retorno de sesion, definida solo en la ultima barra de cada dia.
    session_return = intraday_return.where(is_last_rth_bar)
    daily_series = session_return.dropna()

    min_periods = max(5, n_dias // 3)
    # Cuartil inferior calculado con una ventana movil de dias PASADOS.
    rolling_quantile = daily_series.rolling(window=n_dias, min_periods=min_periods).quantile(cuartil)
    # Se desplaza un dia hacia adelante (shift positivo = usa solo el pasado) para que
    # el umbral del dia actual se calcule EXCLUSIVAMENTE con dias anteriores a el.
    rolling_quantile_prev = rolling_quantile.shift(1)

    # Se propaga el ultimo umbral conocido (calculado con dias ya cerrados) hacia las
    # barras siguientes hasta el proximo cierre de sesion. method='ffill' solo mira hacia atras.
    quantile_threshold = rolling_quantile_prev.reindex(idx, method="ffill")

    out = pd.DataFrame(index=idx)
    out["is_first_rth_bar"] = is_first_rth_bar.astype(float)
    out["is_last_rth_bar"] = is_last_rth_bar.astype(float)
    out["intraday_return"] = intraday_return
    out["session_return"] = session_return
    out["quantile_threshold"] = quantile_threshold
    return out


def generate_signals(df, umbral, n_dias, cuartil):
    ind = indicators(df, umbral, n_dias, cuartil)

    is_first_rth_bar = ind["is_first_rth_bar"] > 0.5
    is_last_rth_bar = ind["is_last_rth_bar"] > 0.5
    intraday_return = ind["intraday_return"]
    quantile_threshold = ind["quantile_threshold"]

    umbral_frac = umbral / 100.0

    sesion_debil = (
        is_last_rth_bar
        & (intraday_return < -umbral_frac)
        & (intraday_return < quantile_threshold)
    )

    entries = sesion_debil.fillna(False)
    # Salida incondicional: primera barra de la sesion regular siguiente.
    exits = is_first_rth_bar.fillna(False)

    return entries, exits