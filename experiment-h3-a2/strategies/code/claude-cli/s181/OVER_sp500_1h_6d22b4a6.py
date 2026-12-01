import numpy as np
import pandas as pd

PARAM_SPACE = {
    "periodo": (5, 30, "int"),
    "hora_cierre": (13, 23, "int"),
    "hora_apertura": (5, 18, "int"),
    "max_barras": (5, 60, "int"),
}


def indicators(df, periodo, hora_cierre, hora_apertura, max_barras):
    close = df["close"]
    hour = df.index.hour

    # Serie de cierres SOLO en la barra que corresponde al cierre de la
    # sesión americana declarado por hora_cierre. El resto queda NaN.
    is_close_bar = pd.Series(hour == hora_cierre, index=df.index)
    close_en_cierre = close.where(is_close_bar)

    # Media móvil simple calculada únicamente sobre esa serie de cierres de
    # sesión (una observación por día hábil), usando solo barras ya
    # cerradas hasta el momento (rolling causal, sin shift negativo).
    sma_subserie = close_en_cierre.dropna().rolling(
        window=periodo, min_periods=periodo
    ).mean()

    # Se propaga hacia adelante (ffill) para alinear con el índice completo
    # del dataframe, sin usar nunca información futura: en cada barra de
    # cierre el valor ya está disponible porque se calculó con esa misma
    # barra y anteriores.
    sma_session = sma_subserie.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_close_bar"] = is_close_bar.astype(int)
    out["is_open_bar"] = (hour == hora_apertura).astype(int)
    out["sma_session"] = sma_session
    out["close_minus_sma"] = close - sma_session
    return out


def generate_signals(df, periodo, hora_cierre, hora_apertura, max_barras):
    ind = indicators(df, periodo, hora_cierre, hora_apertura, max_barras)

    close = df["close"].to_numpy()
    hour = ind["hour"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy().astype(bool)
    sma_session = ind["sma_session"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if hour[i] == hora_apertura or barras_en_posicion >= max_barras:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if is_close_bar[i] and not np.isnan(sma_session[i]) and close[i] > sma_session[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits