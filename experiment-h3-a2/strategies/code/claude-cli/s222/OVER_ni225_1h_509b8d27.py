import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 18, "int"),     # hora (huso horario de los datos) de la última barra de la sesión de contado de Tokio
    "rango_mult": (0.4, 3.0, "float"),  # umbral: TR de la jornada < rango_mult * mediana de TR pasada
    "rango_n": (5, 40, "int"),          # nº de jornadas usadas para la mediana del rango
    "hold_bars": (1, 6, "int"),         # barras a mantener tras la reapertura antes de salir
    "max_bars": (6, 72, "int"),         # tope máximo de barras desde la entrada (salida de seguridad)
}


def _session_hours(hora_cierre):
    # Sesión de contado de 6 horas (aprox. 9:00-15:00 JST), ancladas al parámetro
    # hora_cierre (hora de la última barra de la sesión) para permitir calibrar
    # el huso horario de los datos.
    hora_apertura = (hora_cierre - 6) % 24
    hora_ultima_barra = (hora_cierre - 1) % 24
    return hora_apertura, hora_ultima_barra


def indicators(df, hora_cierre, rango_mult, rango_n, hold_bars, max_bars):
    hora_apertura, hora_ultima_barra = _session_hours(hora_cierre)

    hours = df.index.hour
    is_session = (hours >= hora_apertura) & (hours <= hora_ultima_barra)
    is_last_session_bar = (hours == hora_ultima_barra)
    is_reopen_bar = (hours == hora_apertura)

    dates = df.index.normalize()

    session_frame = pd.DataFrame(
        {
            "date": dates,
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
        }
    )[is_session]

    daily_high = session_frame.groupby("date")["high"].max()
    daily_low = session_frame.groupby("date")["low"].min()
    daily_close = session_frame.groupby("date")["close"].last()

    prev_close = daily_close.shift(1)
    tr_components = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    )
    tr_daily = tr_components.max(axis=1)

    # Mediana de las últimas rango_n jornadas, sin incluir la jornada actual
    # (shift(1) antes del rolling): solo datos ya cerrados.
    mediana_rango_diaria = tr_daily.shift(1).rolling(rango_n, min_periods=rango_n).median()
    ratio_diario = tr_daily / mediana_rango_diaria

    tr_dia = pd.Series(np.nan, index=df.index)
    mediana_rango = pd.Series(np.nan, index=df.index)
    ratio = pd.Series(np.nan, index=df.index)

    fechas_cierre = dates[is_last_session_bar]
    tr_dia.loc[is_last_session_bar] = tr_daily.reindex(fechas_cierre).to_numpy()
    mediana_rango.loc[is_last_session_bar] = mediana_rango_diaria.reindex(fechas_cierre).to_numpy()
    ratio.loc[is_last_session_bar] = ratio_diario.reindex(fechas_cierre).to_numpy()

    rango_contenido = (ratio < rango_mult) & ratio.notna()

    out = pd.DataFrame(index=df.index)
    out["tr_dia"] = tr_dia
    out["mediana_rango"] = mediana_rango
    out["ratio"] = ratio
    out["rango_contenido"] = rango_contenido.astype(float)
    out["is_last_session_bar"] = is_last_session_bar.astype(float)
    out["is_reopen_bar"] = is_reopen_bar.astype(float)

    return out


def generate_signals(df, hora_cierre, rango_mult, rango_n, hold_bars, max_bars):
    ind = indicators(df, hora_cierre, rango_mult, rango_n, hold_bars, max_bars)

    condition = (ind["is_last_session_bar"].astype(bool) & ind["rango_contenido"].astype(bool)).to_numpy()
    reopen_arr = ind["is_reopen_bar"].astype(bool).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    reopen_count = 0

    for i in range(n):
        if not in_position:
            if condition[i]:
                entries_arr[i] = True
                in_position = True
                entry_i = i
                reopen_count = 0
        else:
            if reopen_arr[i]:
                reopen_count += 1
                if reopen_count >= hold_bars:
                    exits_arr[i] = True
                    in_position = False
                    continue
            if (i - entry_i) >= max_bars:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits