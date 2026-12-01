import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_gap": (0.3, 1.5, "float"),
    "k_barras": (2, 12, "int"),
    "hora_cierre": (10, 13, "int"),
    "mult_atr_stop": (0.5, 2.5, "float"),
    "periodo_atr": (5, 30, "int"),
}


def _sesion_id(idx):
    return pd.Series(idx.date, index=idx)


def _atr_diario(df, periodo_atr):
    # ATR diario aproximado a partir de barras intradía agregadas a día,
    # calculado solo con información pasada (sin la barra del día actual).
    dia = df.index.date
    high_d = df["high"].groupby(dia).max()
    low_d = df["low"].groupby(dia).min()
    close_d = df["close"].groupby(dia).last()
    close_prev_d = close_d.shift(1)

    tr = pd.concat(
        [
            (high_d - low_d),
            (high_d - close_prev_d).abs(),
            (low_d - close_prev_d).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_d = tr.rolling(periodo_atr, min_periods=periodo_atr).mean()
    # Se desplaza un día para que el ATR usado en la sesión actual solo
    # incorpore información hasta el cierre del día anterior.
    atr_d_shift = atr_d.shift(1)
    return atr_d_shift, close_d


def indicators(df, umbral_gap, k_barras, hora_cierre, mult_atr_stop, periodo_atr):
    idx = df.index
    dia = pd.Series(idx.date, index=idx)

    atr_d_shift, close_d = _atr_diario(df, periodo_atr)

    # Mapear el ATR (calculado con datos hasta el día anterior) y el cierre
    # del día anterior a cada barra intradía según su fecha de sesión.
    atr_por_barra = dia.map(atr_d_shift)
    close_prev_sesion = dia.map(close_d.shift(1))

    # Índice de barra dentro de cada sesión (0 = primera barra del día).
    n_barra_sesion = idx.to_series().groupby(dia).cumcount()

    # Open de la primera barra de la sesión.
    open_primera = df["open"].groupby(dia).transform("first")

    gap = (open_primera - close_prev_sesion) / atr_por_barra.replace(0, np.nan)

    # Mínimo acumulado dentro de la sesión, usando solo barras anteriores
    # a la actual (shift(1) dentro del grupo evita mirar la barra propia).
    low_prev_min = (
        df["low"].groupby(dia).apply(lambda s: s.shift(1).cummin())
    )
    low_prev_min.index = low_prev_min.index.droplevel(0)
    low_prev_min = low_prev_min.reindex(idx)

    # Mínimo de la sesión hasta la barra actual (inclusive), para el stop.
    low_sesion_hasta_ahora = df["low"].groupby(dia).cummin()

    minutos = idx.hour * 60 + idx.minute
    hora_limite_min = hora_cierre * 60

    out = pd.DataFrame(index=idx)
    out["gap"] = gap
    out["atr_diario_shift"] = atr_por_barra
    out["close_prev_sesion"] = close_prev_sesion
    out["n_barra_sesion"] = n_barra_sesion
    out["low_min_previo_sesion"] = low_prev_min
    out["low_sesion_hasta_ahora"] = low_sesion_hasta_ahora
    out["minutos_dia"] = minutos
    out["hora_limite_min"] = hora_limite_min
    out["stop_nivel"] = low_sesion_hasta_ahora - mult_atr_stop * atr_por_barra
    return out


def generate_signals(df, umbral_gap, k_barras, hora_cierre, mult_atr_stop, periodo_atr):
    ind = indicators(df, umbral_gap, k_barras, hora_cierre, mult_atr_stop, periodo_atr)
    idx = df.index
    dia = pd.Series(idx.date, index=idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    gap_ok = ind["gap"] < -umbral_gap
    barra_valida = ind["n_barra_sesion"] == k_barras
    no_nuevo_minimo = df["close"] > ind["low_min_previo_sesion"]

    cond_entrada = gap_ok & barra_valida & no_nuevo_minimo & ind["gap"].notna() & ind["low_min_previo_sesion"].notna()
    entries = cond_entrada.fillna(False)

    # Solo una entrada por día: si por construcción hay más de una barra
    # que cumple n_barra_sesion == k_barras (no debería, pero por seguridad)
    # nos quedamos con la primera de cada día.
    entries = entries & (~entries.groupby(dia).cumsum().gt(1).groupby(dia).cummax().shift(1).fillna(False))

    # --- Gestión de salidas por posición abierta, recorriendo barra a barra ---
    en_posicion = False
    close_objetivo = np.nan
    stop_nivel = np.nan
    limite_min = np.nan
    dia_actual = None

    closes = df["close"].values
    stops = ind["stop_nivel"].values
    minutos = ind["minutos_dia"].values
    hora_lim = ind["hora_limite_min"].values
    close_prev = ind["close_prev_sesion"].values
    dias_arr = dia.values

    entries_arr = entries.values
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if en_posicion:
            # Cambio de sesión sin haber salido: forzar salida en la última
            # barra de la sesión anterior (protección, no debería ocurrir
            # normalmente porque la salida por hora_cierre actúa antes).
            if dias_arr[i] != dia_actual:
                exits_arr[i - 1] = True
                en_posicion = False

        if en_posicion:
            precio = closes[i]
            salida = False
            if precio >= close_objetivo:
                salida = True
            elif minutos[i] >= limite_min:
                salida = True
            elif precio <= stop_nivel:
                salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            dia_actual = dias_arr[i]
            close_objetivo = close_prev[i]
            stop_nivel = stops[i]
            limite_min = hora_lim[i]

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits