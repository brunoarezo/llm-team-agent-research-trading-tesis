import pandas as pd
import numpy as np

# --- Constantes de horario de mercado (NO optimizables, derivadas del calendario
# de la sesion de contado de Tokio, asumiendo el indice del dataframe en hora local
# de mercado): la sesion vespertina cierra ~15:00 JST. La barra horaria que cierra
# a las 15:00 es la ULTIMA barra de la sesion; la que cierra a las 14:00 es la
# PENULTIMA (barra de entrada, tramo final antes de la subasta de cierre).
SESSION_ENTRY_HOUR = 14
SESSION_LAST_HOUR = 15

PARAM_SPACE = {
    "drop_k": (0.3, 3.0, "float"),
    "panic_k": (1.0, 6.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (1, 6, "int"),
}


def _daily_atr_disponible(df, atr_n):
    """ATR diario calculado SOLO con jornadas anteriores al dia en curso.

    Se agregan barras horarias en velas diarias (high/low/close del dia), se
    calcula el ATR diario clasico (True Range con cierre previo) y se desplaza
    UNA jornada completa (shift(1)) antes de "servirlo" a las barras intradia.
    Asi, el ATR usado en cualquier barra del dia d proviene unicamente de datos
    hasta el dia d-1 (jamas del propio dia d, ni de dias posteriores).
    """
    dates = df.index.normalize()
    daily_high = df["high"].groupby(dates).max()
    daily_low = df["low"].groupby(dates).min()
    daily_close = df["close"].groupby(dates).last()

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Disponible al INICIO del dia d: ATR calculado con datos hasta d-1.
    atr_disponible_por_dia = atr_daily.shift(1)
    return atr_disponible_por_dia, dates


def indicators(df, drop_k, panic_k, atr_n, hold_max):
    dates = df.index.normalize()
    hour = df.index.hour

    # --- Referencia intradia: close de la PRIMERA barra vista ese dia.
    # cumcount() solo cuenta filas anteriores dentro del grupo (informacion
    # estrictamente pasada/presente); no requiere conocer cuantas barras
    # tendra el dia en total, por lo que no usa datos futuros.
    posicion_en_dia = df.groupby(dates).cumcount()
    es_primera_barra_vista = posicion_en_dia == 0
    ref_raw = df["close"].where(es_primera_barra_vista)
    ref = ref_raw.groupby(dates).ffill()

    # --- ATR de contexto (solo con jornadas previas, ver _daily_atr_disponible).
    atr_disponible_por_dia, _ = _daily_atr_disponible(df, atr_n)
    atr_avail = pd.Series(atr_disponible_por_dia.reindex(dates).to_numpy(), index=df.index)

    intraday_return = df["close"] - ref
    drop_threshold = ref - drop_k * atr_avail
    panic_threshold = ref - panic_k * atr_avail

    # --- Barras del tramo final de sesion: identificadas por HORA FIJA del
    # propio timestamp de la barra (no por agregados del grupo), por lo que
    # no requieren saber si vendran mas barras ese dia.
    is_entry_bar = (hour == SESSION_ENTRY_HOUR).astype(float)
    is_exit_bar = (hour == SESSION_LAST_HOUR).astype(float)

    out = pd.DataFrame(
        {
            "ref": ref,
            "atr_avail": atr_avail,
            "intraday_return": intraday_return,
            "drop_threshold": drop_threshold,
            "panic_threshold": panic_threshold,
            "is_entry_bar": is_entry_bar,
            "is_exit_bar": is_exit_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_k, panic_k, atr_n, hold_max):
    ind = indicators(df, drop_k, panic_k, atr_n, hold_max)

    valid = ind["ref"].notna() & ind["atr_avail"].notna()
    is_entry_bar = ind["is_entry_bar"] > 0.5
    is_exit_bar = ind["is_exit_bar"] > 0.5

    # (a) presion vendedora acumulada: cierre actual por debajo de ref - drop_k*ATR
    drop_condition = df["close"] < ind["drop_threshold"]
    # (b) exclusion de panico direccional: el retorno del dia no debe ser peor
    # que -panic_k*ATR (si lo es, es flujo informado, no liquidez forzada)
    not_panic = df["close"] > ind["panic_threshold"]

    entries = (is_entry_bar & drop_condition & not_panic & valid).fillna(False)

    # Salida anticipada: el precio recupera la referencia de apertura del dia.
    recovered = df["close"] >= ind["ref"]

    # Salida forzada por hold_max barras desde la entrada (cubre sesiones
    # cortas/festivos donde no llega a existir la barra de cierre esperada).
    # Esto solo programa hacia adelante un flag de salida a partir de una
    # entrada ya conocida (posicion pasada); no consulta precios futuros.
    n = len(df)
    entries_arr = entries.to_numpy()
    forced_exit = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries_arr)
    for pos in entry_positions:
        forced_pos = pos + int(hold_max)
        if forced_pos < n:
            forced_exit[forced_pos] = True
        else:
            forced_exit[n - 1] = True
    forced_exit_s = pd.Series(forced_exit, index=df.index)

    exits = (is_exit_bar | recovered | forced_exit_s).fillna(False)

    return entries.astype(bool), exits.astype(bool)