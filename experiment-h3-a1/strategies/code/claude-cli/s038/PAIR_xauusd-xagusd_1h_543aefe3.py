import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),      # nº de sesiones de reapertura pasadas usadas para media/std del gap
    "umbral_z": (0.5, 2.5, "float"),  # |z| a partir del cual el spread se considera mal valorado
    "stop_z": (1.5, 4.5, "float"),    # |z| a partir del cual se asume recotización real (stop)
    "hold_bars": (2, 14, "int"),      # nº de barras de 1h tras la reapertura hasta cierre por tiempo
}


def _build_state(df_a, df_b, ventana):
    """Construye, sin usar información futura, todas las series intermedias
    necesarias: log-retornos por barra, detección de la barra de reapertura
    diaria, dislocación acumulada desde la reapertura y su z-score."""
    idx = df_a.index
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    ra = np.log(close_a) - np.log(close_a).shift(1)
    rb = np.log(close_b) - np.log(close_b).shift(1)
    raw_spread = ra - rb  # retorno relativo del spread en CADA barra (causal)

    # Barra de reapertura diaria: primera barra de cada fecha nueva del índice.
    day_key = pd.Series(idx.date, index=idx)
    is_reopen = day_key.ne(day_key.shift(1))
    is_reopen.iloc[0] = False  # sin día previo, no hay hueco que medir

    # Identificador de sesión: se incrementa exactamente en cada reapertura.
    day_group = is_reopen.cumsum()

    # Dislocación acumulada desde la reapertura (en la propia barra de
    # reapertura coincide exactamente con s_t del hueco; después va
    # reflejando, barra a barra, cuánto se ha corregido).
    session_cum_spread = raw_spread.groupby(day_group).cumsum()

    # Barras transcurridas desde la reapertura de la sesión actual (0,1,2,...).
    bars_since_reopen = day_group.groupby(day_group).cumcount()

    # Media/desviación del gap de reapertura usando SOLO las N sesiones
    # anteriores (shift(1) excluye la sesión actual: cero look-ahead).
    s_reopen_vals = raw_spread[is_reopen]
    roll_mean = s_reopen_vals.shift(1).rolling(window=int(ventana), min_periods=int(ventana)).mean()
    roll_std = s_reopen_vals.shift(1).rolling(window=int(ventana), min_periods=int(ventana)).std()

    mean_full = roll_mean.reindex(idx).ffill()
    std_full = roll_std.reindex(idx).ffill()
    std_full = std_full.where(std_full > 0, np.nan)

    z = (session_cum_spread - mean_full) / std_full

    out = pd.DataFrame(index=idx)
    out["ra"] = ra
    out["rb"] = rb
    out["raw_spread"] = raw_spread
    out["is_reopen"] = is_reopen
    out["session_cum_spread"] = session_cum_spread
    out["bars_since_reopen"] = bars_since_reopen
    out["mean_reopen"] = mean_full
    out["std_reopen"] = std_full
    out["z"] = z
    return out


def indicators(df_a, df_b, ventana, umbral_z, stop_z, hold_bars):
    state = _build_state(df_a, df_b, ventana)
    # umbral_z, stop_z y hold_bars no cambian los indicadores continuos en sí
    # (son umbrales de decisión), se exponen igualmente para trazabilidad.
    state["umbral_z"] = float(umbral_z)
    state["stop_z"] = float(stop_z)
    state["hold_bars"] = int(hold_bars)
    return state


def generate_signals(df_a, df_b, ventana, umbral_z, stop_z, hold_bars):
    state = _build_state(df_a, df_b, ventana)
    z = state["z"]
    is_reopen = state["is_reopen"]
    bars_since_reopen = state["bars_since_reopen"]

    umbral_z = float(umbral_z)
    stop_z = float(stop_z)
    hold_bars = int(hold_bars)

    # Entradas: solo en la barra de reapertura, y mutuamente excluyentes por
    # construcción (umbral_z > 0 impide z < -umbral_z y z > umbral_z a la vez).
    entradas_largo = is_reopen & (z < -umbral_z)
    entradas_corto = is_reopen & (z > umbral_z)

    # Salidas: se evalúan en TODAS las barras (no solo en la reapertura), con
    # el mismo z continuo. exit_long ya es verdadera en cuanto z >= 0, y como
    # entradas_corto exige z > umbral_z > 0, exit_long siempre se dispara en
    # la misma barra (o antes) que una entrada en corto -- así un giro directo
    # del spread (de muy barato a muy caro en una sola barra) siempre cierra
    # la posición larga abierta antes o junto con la apertura de la corta.
    # Simétricamente para exit_short frente a entradas_largo.
    salidas_largo = (z >= 0.0) | (z <= -stop_z) | (bars_since_reopen >= hold_bars)
    salidas_corto = (z <= 0.0) | (z >= stop_z) | (bars_since_reopen >= hold_bars)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto