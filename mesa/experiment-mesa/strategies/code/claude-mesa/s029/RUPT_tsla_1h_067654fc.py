import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (3, 50, "int"),
    "p": (0.05, 0.9, "float"),
    "hold": (10, 120, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n, p, hold):
    hour = df.index.hour
    is_premarket = hour == 15  # barra de broker 15: premercado integro, excluida del eje

    tr = _true_range(df)

    # Serie filtrada: excluye por completo la barra de broker 15 de todos los
    # indicadores, de modo que el eje no mide "que hora es" sino "cuanta compresion hay".
    mask = ~is_premarket
    idx_f = df.index[mask]
    tr_f = tr.loc[idx_f]
    high_f = df["high"].loc[idx_f]

    # ATR_n y ATR500 medidos sobre ventanas que TERMINAN EN t-1 (shift(1)),
    # nunca incluyen la barra t: evita exigir compresion y expansion a la vez.
    atr_n_f = tr_f.rolling(n, min_periods=n).mean().shift(1)
    atr500_f = tr_f.rolling(500, min_periods=500).mean().shift(1)
    comp_f = atr_n_f / atr500_f

    # nivel_t: maximo de los high de las n barras cerradas ANTERIORES a t.
    nivel_f = high_f.rolling(n, min_periods=n).max().shift(1)

    # Umbral de compuerta: quantil p de comp sobre las 500 barras cerradas
    # anteriores a t (comp_f ya usa solo datos hasta t-1; el shift(1) adicional
    # desplaza la ventana para que el quantil tampoco toque comp_t).
    thresh_f = comp_f.shift(1).rolling(500, min_periods=500).quantile(p)

    nivel = nivel_f.reindex(df.index)
    comp = comp_f.reindex(df.index)
    comp_threshold = thresh_f.reindex(df.index)
    atr_n = atr_n_f.reindex(df.index)
    atr500 = atr500_f.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["true_range"] = tr
    out["atr_n"] = atr_n
    out["atr500"] = atr500
    out["comp"] = comp
    out["nivel"] = nivel
    out["comp_threshold"] = comp_threshold
    return out


def generate_signals(df, n, p, hold):
    ind = indicators(df, n, p, hold)
    hour = ind["hour"]
    close = df["close"]

    # Senal cruda: quiebre del techo previo + compuerta de compresion + no es
    # la primera barra operable de la sesion (barras de broker 15 y 16 vetadas).
    raw_entry = (
        (close > ind["nivel"])
        & (ind["comp"] <= ind["comp_threshold"])
        & (~hour.isin([15, 16]))
    )
    raw_entry = raw_entry.fillna(False).to_numpy()
    hour_arr = hour.to_numpy()

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    exit_target = -1

    for i in range(n_bars):
        if in_position:
            # Salida unica por tiempo: cierra en la barra entrada+hold, salvo
            # que esa barra sea la de broker 15 (premercado), en cuyo caso se
            # posterga al cierre de la siguiente barra operable (broker 16).
            if i >= exit_target and hour_arr[i] != 15:
                exits.iat[i] = True
                in_position = False
            continue

        if raw_entry[i]:
            entries.iat[i] = True
            in_position = True
            exit_target = i + hold

    return entries, exits