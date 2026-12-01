import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_tras_apertura": (1, 8, "int"),
    "tramo_final": (1, 8, "int"),
    "empuje_umbral": (0.2, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def _daily_building_blocks(df, tramo_final):
    """Construye, de forma causal, los bloques diarios necesarios:
    - bar_in_session: posición de la barra dentro de la sesión del día (solo
      cuenta barras ya vistas hoy, no usa el total de barras del día).
    - empuje_prev: retorno normalizado del tramo final del día ANTERIOR
      (D-1), ya cerrado y materializado, asignado a todas las barras del
      día D.
    - cap_bar_idx: cota del índice de "última barra de la sesión" estimada
      SOLO con el máximo histórico de longitud de sesión visto en días
      pasados (shift(1) + expanding().max()), nunca con el largo del día en
      curso.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=20, min_periods=20).mean()

    date_key = pd.Series(df.index.normalize(), index=df.index)

    tmp = pd.DataFrame({"close": close, "atr": atr, "date_key": date_key})

    # Posición dentro de la sesión: solo barras ya ocurridas hoy (causal).
    bar_in_session = tmp.groupby("date_key").cumcount()

    # --- Retorno del tramo final de cada día, calculado SOLO con los datos
    # de ese mismo día (que para cualquier día anterior al actual ya está
    # cerrado). Luego se desplaza un día hacia adelante para asignarlo al
    # día siguiente: así nunca se usa en el propio día en que ocurrió.
    def _day_calc(g):
        if len(g) > tramo_final:
            ret = g["close"].iloc[-1] - g["close"].iloc[-1 - tramo_final]
            atr_last = g["atr"].iloc[-1]
        else:
            ret = np.nan
            atr_last = np.nan
        return pd.Series({"ret": ret, "atr_last": atr_last})

    daily = tmp.groupby("date_key").apply(_day_calc)
    daily_norm = daily["ret"] / daily["atr_last"]
    daily_norm_prev = daily_norm.shift(1)  # valor de D-1 alineado al día D
    empuje_prev = date_key.map(daily_norm_prev)

    # --- Longitud de sesión: usamos solo el máximo histórico de días
    # PASADOS (shift(1) sobre el conteo diario + expanding max), nunca el
    # conteo del día en curso (que requeriría conocer barras futuras).
    day_count = tmp.groupby("date_key").size()
    day_count_known = day_count.shift(1)
    expanding_max_len = day_count_known.expanding().max()
    cap_series = expanding_max_len - 1  # índice de última barra estimado
    cap_bar_idx = date_key.map(cap_series)

    return pd.DataFrame(
        {
            "atr": atr,
            "bar_in_session": bar_in_session,
            "empuje_prev": empuje_prev,
            "cap_bar_idx": cap_bar_idx,
        },
        index=df.index,
    )


def indicators(df, barras_tras_apertura, tramo_final, empuje_umbral, hold_bars):
    out = _daily_building_blocks(df, tramo_final)
    out["umbral_negativo"] = -float(empuje_umbral)
    return out


def generate_signals(df, barras_tras_apertura, tramo_final, empuje_umbral, hold_bars):
    ind = indicators(df, barras_tras_apertura, tramo_final, empuje_umbral, hold_bars)

    bar_in_session = ind["bar_in_session"]
    empuje_prev = ind["empuje_prev"]
    cap_bar_idx = ind["cap_bar_idx"]

    entries = (bar_in_session == barras_tras_apertura) & (empuje_prev < -empuje_umbral)
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada. shift
    # positivo = mirar hacia atrás en el tiempo (causal): en la barra t solo
    # se usa si hubo una entrada en t - hold_bars, dato ya conocido.
    exits_hold = entries.shift(hold_bars, fill_value=False)

    # Salida forzada de fin de sesión, usando solo la cota histórica (no la
    # longitud del día en curso).
    exits_forced = (bar_in_session >= cap_bar_idx).fillna(False)

    exits = (exits_hold | exits_forced).astype(bool)

    return entries, exits