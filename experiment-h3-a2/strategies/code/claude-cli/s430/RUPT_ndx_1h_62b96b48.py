import numpy as np
import pandas as pd

# Duración fija de la ventana del contado en barras de 1h (~6.5h de sesión
# bursátil redondeada a barras horarias). No es un parámetro libre: es un
# hecho de calendario/microestructura, no algo que se optimice.
SESSION_BARS = 7

PARAM_SPACE = {
    "open_bars": (1, 5, "int"),
    "margen_atr": (0.0, 0.5, "float"),
    "atr_len": (10, 100, "int"),
    "noche_max": (0.2, 3.0, "float"),
    "hora_apertura": (10, 18, "int"),
}


def _session_date(df, hora_apertura):
    # Agrupa cada barra con todas las barras de su "día bursátil": desde la
    # barra de apertura del contado (hora == hora_apertura) hasta la barra
    # justo antes de la próxima apertura (incluye el tramo nocturno
    # siguiente). Depende solo del propio timestamp de la barra, nunca de
    # información futura.
    shifted = df.index - pd.Timedelta(hours=hora_apertura)
    return pd.Series(shifted.floor("D"), index=df.index)


def _atr_prior(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    # Se exige explícitamente que el ATR use solo barras anteriores a la
    # actual: un shift adicional respecto al ATR "normal".
    return atr.shift(1)


def _bloques(df, open_bars, atr_len, hora_apertura):
    session_date = _session_date(df, hora_apertura)
    hours_since_open = pd.Series(
        (df.index.hour - hora_apertura) % 24, index=df.index
    )

    is_cash = hours_since_open < SESSION_BARS
    is_range_bar = hours_since_open < open_bars

    # Rango de apertura: máximo/mínimo causal (cummax/cummin) de las
    # primeras `open_bars` barras de la ventana, congelado una vez termina
    # la formación del rango.
    range_high = df["high"].where(is_range_bar).groupby(session_date).cummax()
    range_low = df["low"].where(is_range_bar).groupby(session_date).cummin()
    range_high = range_high.groupby(session_date).ffill()
    range_low = range_low.groupby(session_date).ffill()

    atr_prior = _atr_prior(df, atr_len)
    prev_close = df["close"].shift(1)
    atr_ret = atr_prior / prev_close

    # Retorno nocturno real: apertura de la primera barra de la ventana de
    # hoy vs. cierre de la última barra de la ventana del contado del día
    # bursátil anterior (medido con barras reales, no con huecos de open).
    mask_first = hours_since_open == 0
    mask_lastcash = hours_since_open == (SESSION_BARS - 1)

    first_open_by_day = df["open"].where(mask_first).groupby(session_date).first()
    last_close_by_day = df["close"].where(mask_lastcash).groupby(session_date).first()

    prev_last_close = last_close_by_day.reindex(
        first_open_by_day.index - pd.Timedelta(days=1)
    )
    prev_last_close.index = first_open_by_day.index

    with np.errstate(divide="ignore", invalid="ignore"):
        ret_noche_by_day = np.log(first_open_by_day / prev_last_close)

    ret_noche = session_date.map(ret_noche_by_day)

    return {
        "session_date": session_date,
        "hours_since_open": hours_since_open,
        "is_cash": is_cash,
        "is_range_bar": is_range_bar,
        "range_high": range_high,
        "range_low": range_low,
        "atr_prior": atr_prior,
        "atr_ret": atr_ret,
        "ret_noche": ret_noche,
    }


def indicators(df, open_bars, margen_atr, atr_len, noche_max, hora_apertura):
    b = _bloques(df, open_bars, atr_len, hora_apertura)

    umbral_entrada = b["range_high"] + margen_atr * b["atr_prior"]
    umbral_noche = noche_max * b["atr_ret"]

    out = pd.DataFrame(index=df.index)
    out["rango_apertura_max"] = b["range_high"]
    out["rango_apertura_min"] = b["range_low"]
    out["atr_prior"] = b["atr_prior"]
    out["atr_ret"] = b["atr_ret"]
    out["ret_noche"] = b["ret_noche"]
    out["umbral_entrada"] = umbral_entrada
    out["umbral_noche"] = umbral_noche
    out["hours_since_open"] = b["hours_since_open"].astype(float)
    out["is_cash"] = b["is_cash"].astype(float)
    return out


def generate_signals(df, open_bars, margen_atr, atr_len, noche_max, hora_apertura):
    b = _bloques(df, open_bars, atr_len, hora_apertura)

    close = df["close"]
    hours_since_open = b["hours_since_open"]
    is_cash = b["is_cash"]
    session_date = b["session_date"]
    range_high = b["range_high"]
    atr_prior = b["atr_prior"]
    atr_ret = b["atr_ret"]
    ret_noche = b["ret_noche"]

    umbral_entrada = range_high + margen_atr * atr_prior
    desequilibrio_ok = ret_noche.abs() < (noche_max * atr_ret)

    post_rango = is_cash & (hours_since_open >= open_bars)

    candidato = (
        post_rango
        & range_high.notna()
        & atr_prior.notna()
        & ret_noche.notna()
        & (close > umbral_entrada)
        & desequilibrio_ok
    )

    # Una sola entrada por día bursátil: solo la primera barra candidata.
    candidato_cumsum = candidato.groupby(session_date).cumsum()
    entries = candidato & (candidato_cumsum == 1)

    # Salida de fin de ventana del contado (nunca overnight).
    salida_cierre = is_cash & (hours_since_open == (SESSION_BARS - 1))

    # Salida por invalidación: el cierre vuelve a caer por debajo del
    # máximo del rango de apertura (la cobertura ya se completó).
    salida_invalidacion = post_rango & range_high.notna() & (close < range_high)

    exits = (salida_cierre | salida_invalidacion).fillna(False)
    entries = entries.fillna(False)

    return entries, exits