import pandas as pd
import numpy as np

# Supuesto de mercado: sesión regular NYSE de ~6.5h representada en barras de 1h
# (típicamente 7 barras por sesión). Es una constante de calendario conocida de
# antemano, no un valor derivado de datos futuros de la serie.
SESSION_BARS = 7

PARAM_SPACE = {
    "barras_al_cierre": (1, 4, "int"),
    "caida_pct": (0.005, 0.05, "float"),
    "ratio_act": (0.3, 1.3, "float"),
}


def _session_id(df):
    # Identificador de sesión por fecha calendario del índice. Solo usa el
    # propio timestamp de cada barra (conocido al cerrar esa barra).
    return pd.Series(df.index.date, index=df.index)


def indicators(df, barras_al_cierre, caida_pct, ratio_act):
    session = _session_id(df)

    # Posición dentro de la sesión, contada solo con barras ya vistas
    # (cumcount es estrictamente causal: no usa información futura).
    bars_elapsed = df.groupby(session).cumcount() + 1
    bars_remaining = SESSION_BARS - bars_elapsed

    # Apertura de la sesión: el primer valor del grupo, disponible desde que
    # esa primera barra cerró (no requiere conocer el futuro de la sesión).
    session_open = df.groupby(session)["open"].transform("first")
    session_return = (df["close"] - session_open) / session_open

    # Media de actividad de tics de las barras PREVIAS de la misma sesión
    # (shift(1) antes de expanding(): excluye la barra actual y nunca mira
    # hacia adelante).
    avg_prev_vol = df.groupby(session)["volume"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    vol_ratio = df["volume"] / avg_prev_vol

    range_mid = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bars_elapsed"] = bars_elapsed
    out["bars_remaining"] = bars_remaining
    out["session_return"] = session_return
    out["vol_ratio"] = vol_ratio
    out["range_mid"] = range_mid
    out["avg_prev_vol"] = avg_prev_vol
    return out


def generate_signals(df, barras_al_cierre, caida_pct, ratio_act):
    ind = indicators(df, barras_al_cierre, caida_pct, ratio_act)
    session = _session_id(df)

    target_remaining = barras_al_cierre - 1
    is_target_bar = ind["bars_remaining"] == target_remaining

    cond_caida = ind["session_return"] < -caida_pct
    cond_actividad = ind["vol_ratio"] < ratio_act
    cond_mitad = df["close"] < ind["range_mid"]
    cond_datos_validos = ind["avg_prev_vol"].notna()

    entries = (
        is_target_bar
        & cond_caida
        & cond_actividad
        & cond_mitad
        & cond_datos_validos
    ).fillna(False)

    # Primera barra de cada sesión: comparación causal entre la barra actual
    # y la anterior (bars_elapsed == 1), sin mirar al futuro.
    is_first_bar_of_session = ind["bars_elapsed"] == 1

    # Nivel del máximo de la barra de entrada, propagado hacia adelante solo
    # con información ya conocida (ffill causal) y desplazado una barra para
    # no disparar la salida en la misma vela de entrada.
    entry_high_raw = df["high"].where(entries)
    entry_high_level = entry_high_raw.ffill().shift(1)

    cond_supera_maximo = df["high"] > entry_high_level

    exits = (is_first_bar_of_session | cond_supera_maximo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits