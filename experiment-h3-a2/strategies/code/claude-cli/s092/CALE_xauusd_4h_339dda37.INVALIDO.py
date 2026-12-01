import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (2, 12, "int"),          # barras hacia atrás para medir la debilidad previa al cierre del viernes
    "lookback_threshold": (-0.03, 0.01, "float"),  # retorno máximo admitido en ese lookback (negativo = venta de descarga)
    "hold_bars": (1, 8, "int"),            # barras a mantener la posición tras la reapertura
    "take_pct": (0.002, 0.05, "float"),    # objetivo de beneficio como fracción del precio de entrada
    "friday_hour": (12, 22, "int"),        # hora (0-23) a partir de la cual una barra de viernes/lunes se considera "de cierre de jornada"
}


def _session_flags(df, friday_hour):
    """Devuelve flags booleanos (como float 0/1) basados únicamente en el
    propio timestamp de cada barra: día de la semana y hora. No usa ninguna
    barra futura, solo atributos de la barra actual."""
    weekday = df.index.dayofweek  # 0=lunes ... 4=viernes
    hour = df.index.hour

    is_friday_late = (weekday == 4) & (hour >= friday_hour)
    is_monday_late = (weekday == 0) & (hour >= friday_hour)

    return weekday, hour, is_friday_late, is_monday_late


def indicators(df, n_lookback, lookback_threshold, hold_bars, take_pct, friday_hour):
    close = df["close"]

    weekday, hour, is_friday_late, is_monday_late = _session_flags(df, friday_hour)

    # Retorno causal de las últimas n_lookback barras hasta la barra actual (incluida).
    ret_lookback = close.pct_change(n_lookback)

    # Condición de entrada candidata (barra tardía de viernes + debilidad previa).
    entry_candidate = is_friday_late.astype(float) * (ret_lookback <= lookback_threshold).astype(float)

    # Precio de entrada propagado hacia adelante SOLO con información pasada (ffill,
    # nunca bfill): mientras no hay entrada nueva, mantiene el último precio de entrada conocido.
    entry_price = close.where(entry_candidate.astype(bool)).ffill()
    target_price = entry_price * (1.0 + take_pct)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["hour"] = hour
    out["ret_lookback"] = ret_lookback
    out["is_friday_late"] = is_friday_late.astype(float)
    out["is_monday_late"] = is_monday_late.astype(float)
    out["entry_price"] = entry_price
    out["target_price"] = target_price
    return out


def generate_signals(df, n_lookback, lookback_threshold, hold_bars, take_pct, friday_hour):
    close = df["close"]

    weekday, hour, is_friday_late, is_monday_late = _session_flags(df, friday_hour)

    ret_lookback = close.pct_change(n_lookback)

    # --- Entradas ---
    # Última barra "conocida hasta el momento" de un viernes (por su propia hora,
    # sin mirar ninguna barra futura) con debilidad previa suficiente.
    entries = is_friday_late & (ret_lookback <= lookback_threshold)
    entries = entries.fillna(False)

    # --- Salidas ---
    # 1) Salida por tiempo: hold_bars barras después de la entrada.
    #    shift(hold_bars) con hold_bars > 0 mira hacia ATRÁS (barras ya cerradas),
    #    nunca hacia adelante.
    exit_hold = entries.shift(hold_bars, fill_value=False)

    # 2) Salida por objetivo de beneficio, usando el precio de entrada propagado
    #    solo con información pasada (ffill).
    entry_price = close.where(entries).ffill()
    target_price = entry_price * (1.0 + take_pct)
    exit_tp = close >= target_price
    exit_tp = exit_tp.fillna(False)

    # 3) Salida forzosa al final del lunes, identificada por atributos propios
    #    de la barra actual (día/hora), sin usar barras futuras.
    exit_monday_forced = is_monday_late.fillna(False)

    exits = (exit_hold | exit_tp | exit_monday_forced).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits