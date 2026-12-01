import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (9, 16, "int"),
    "umbral_ret": (0.05, 1.0, "float"),
    "hold_bars": (4, 20, "int"),
    "tp_pct": (0.3, 3.0, "float"),
}


def indicators(df, hora_entrada, umbral_ret, hold_bars, tp_pct):
    idx = df.index
    is_monday = idx.dayofweek == 0

    # Marca la apertura del lunes: la primera barra de cada lunes.
    day_key = idx.normalize()
    monday_day_key = day_key.where(is_monday)
    monday_day_key = pd.Series(monday_day_key, index=idx)

    # Precio de apertura de la sesión del lunes (forward-fill dentro del mismo día,
    # solo usa datos ya observados, nunca futuros).
    open_of_day = df["open"].where(
        day_key != pd.Series(day_key, index=idx).shift(1).fillna(pd.Timestamp("1900-01-01"))
    )

    # Enfoque robusto: para cada barra, apertura de sesión = primer "open" del día calendario.
    df_open_series = df["open"].copy()
    session_open = df_open_series.groupby(day_key).transform("first")

    # Retorno acumulado desde la apertura del lunes hasta el cierre de la barra actual.
    ret_from_monday_open = (df["close"] - session_open) / session_open * 100.0

    # Solo tiene sentido en barras que son lunes; en otros días se deja NaN.
    ret_from_monday_open = ret_from_monday_open.where(is_monday)

    hora = idx.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=idx)

    out = pd.DataFrame(index=idx)
    out["session_open_lunes"] = session_open.where(is_monday)
    out["ret_from_monday_open_pct"] = ret_from_monday_open
    out["es_lunes"] = is_monday
    out["es_hora_entrada"] = es_hora_entrada
    out["umbral_ret_neg"] = -umbral_ret
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, tp_pct):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, tp_pct)

    condicion_entrada = (
        ind["es_lunes"]
        & ind["es_hora_entrada"]
        & (ind["ret_from_monday_open_pct"] < -umbral_ret)
    )
    condicion_entrada = condicion_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(condicion_entrada.to_numpy())
    close_vals = df["close"].to_numpy()

    en_posicion = False
    barra_entrada = -1
    precio_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if i in entry_positions:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                precio_entrada = close_vals[i]
        else:
            barras_transcurridas = i - barra_entrada
            precio_actual = close_vals[i]
            ret_desde_entrada = (precio_actual - precio_entrada) / precio_entrada * 100.0

            toca_tp = ret_desde_entrada >= tp_pct
            toca_tiempo = barras_transcurridas >= hold_bars

            if toca_tp or toca_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                precio_entrada = np.nan

    return entries, exits