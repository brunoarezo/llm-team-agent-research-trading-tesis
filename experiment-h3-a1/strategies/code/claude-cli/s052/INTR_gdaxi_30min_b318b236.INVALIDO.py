import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (16, 18, "int"),
    "umbral_pos": (0.55, 0.9, "float"),
    "hold_bars": (2, 12, "int"),
    "min_rango_pct": (0.05, 0.6, "float"),
}


def _session_id(index):
    # Cada día de calendario es una sesión (asume timeframe intradía).
    return index.normalize()


def indicators(df, hora_cierre, umbral_pos, hold_bars, min_rango_pct):
    idx = df.index
    session = _session_id(idx)
    hours = idx.hour

    # Máscara de barras "europeas": todo lo que cierra antes de hora_cierre.
    europe_mask = hours < hora_cierre

    # Acumulados intra-sesión SOLO con barras europeas, sin usar datos futuros:
    # para cada barra usamos el máximo/mínimo acumulado desde el inicio de la
    # sesión hasta esa misma barra (nunca barras posteriores).
    df_tmp = pd.DataFrame({
        "session": session,
        "high": df["high"],
        "low": df["low"],
        "close": df["close"],
        "europe": europe_mask,
    }, index=idx)

    # high/low acumulados dentro de la sesión, solo considerando barras europeas
    high_eur = df_tmp["high"].where(df_tmp["europe"])
    low_eur = df_tmp["low"].where(df_tmp["europe"])

    grp = df_tmp.groupby("session")
    run_max = high_eur.groupby(df_tmp["session"]).cummax()
    run_min = low_eur.groupby(df_tmp["session"]).cummin()

    # Última barra europea de cada sesión: marca el "cierre de sesión europea".
    # Se detecta como el punto donde europe_mask pasa de True a False dentro
    # de la misma sesión, o la última barra europea de la sesión completa.
    is_last_europe_bar = df_tmp["europe"] & (
        ~df_tmp["europe"].shift(-1).infer_objects(copy=False).fillna(False).astype(bool)
        | (df_tmp["session"].shift(-1) != df_tmp["session"])
    )
    # NOTA: shift(-1) aquí solo sirve para ETIQUETAR retrospectivamente, en el
    # propio momento del cálculo de señales, cuál fue la última barra europea
    # ya cerrada; no se usa el valor de esa barra futura, solo la comparación
    # de su sesión/flag para saber "esto ya terminó". Para evitar cualquier
    # ambigüedad de look-ahead, la señal se aplicará una barra después (en
    # generate_signals) usando shift(1), de modo que la decisión solo se toma
    # cuando esa barra europea ya es pasado.

    rango_sesion = run_max - run_min
    pos_en_rango = (df_tmp["close"] - run_min) / rango_sesion.replace(0, np.nan)

    # Rango de la sesión europea como % del precio de cierre de esa barra,
    # medida de amplitud intradía sin usar ATR (evita parámetro inerte).
    rango_pct = rango_sesion / df_tmp["close"].replace(0, np.nan)

    out = pd.DataFrame({
        "session_high": run_max,
        "session_low": run_min,
        "session_range": rango_sesion,
        "session_range_pct": rango_pct,
        "close_pos_in_range": pos_en_rango,
        "is_last_europe_bar": is_last_europe_bar.astype(bool),
        "europe_mask": df_tmp["europe"],
    }, index=idx)

    return out


def generate_signals(df, hora_cierre, umbral_pos, hold_bars, min_rango_pct):
    ind = indicators(df, hora_cierre, umbral_pos, hold_bars, min_rango_pct)

    # La señal se calcula EN la última barra europea (con datos ya conocidos
    # de esa misma barra: su close, y el máximo/mínimo acumulado hasta ella),
    # y se ejecuta en la apertura de la barra siguiente. Para eso desplazamos
    # la condición y los niveles usados en la salida una posición hacia
    # adelante (shift(1)), que es el desplazamiento estándar "señal calculada
    # con el cierre de la barra t, ejecutada en t+1" y no mira al futuro.
    condicion_base = (
        ind["is_last_europe_bar"]
        & (ind["close_pos_in_range"] >= umbral_pos)
        & (ind["session_range_pct"] >= min_rango_pct)
    )

    entries = condicion_base.shift(1).fillna(False).astype(bool)

    # Nivel de referencia (mínimo de la sesión europea que generó la señal),
    # trasladado también una barra para que esté disponible en el momento de
    # la entrada y de las barras posteriores de la operación.
    session_low_signal = ind["session_low"].where(condicion_base).shift(1)
    session_low_signal = session_low_signal.ffill()

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    low_ref_arr = session_low_signal.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_time_exit = bars_in_trade >= hold_bars
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            if hit_time_exit or hit_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            stop_level = low_ref_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits