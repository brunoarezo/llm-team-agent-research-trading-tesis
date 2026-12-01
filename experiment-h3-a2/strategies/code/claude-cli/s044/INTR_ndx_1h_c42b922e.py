import pandas as pd

# Duración aproximada (en barras de 1h) de la sesión de contado americana
# (~6.5h NYSE, redondeado a 7 barras horarias). Es una constante estructural
# del mercado, no un parámetro libre de la estrategia.
SESSION_HOURS = 7

PARAM_SPACE = {
    "h": (1, 5, "int"),          # horas tras la apertura en las que se evalúa el desplazamiento
    "k": (0.3, 3.0, "float"),    # múltiplo del ATR que debe superar el desplazamiento acumulado
    "n": (5, 30, "int"),         # ventana del ATR (rango verdadero medio)
    "hold_max": (1, 6, "int"),   # nº máximo de barras que se mantiene la posición
}


def _session_context(df):
    day = df.index.normalize()
    # cumcount() solo usa filas ya vistas (pasadas y actual) dentro del día -> causal
    bar_idx = df.groupby(day).cumcount()
    # transform("first") propaga el open de la PRIMERA barra del día (la más temprana
    # cronológicamente), valor ya conocido en el instante de esa barra -> no usa futuro
    session_open = df.groupby(day)["open"].transform("first")
    return bar_idx, session_open


def indicators(df, h, k, n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_idx, session_open = _session_context(df)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    move = close - session_open
    threshold = k * atr

    out = pd.DataFrame(index=df.index)
    out["bar_idx_in_day"] = bar_idx
    out["session_open"] = session_open
    out["atr"] = atr
    out["move"] = move
    out["threshold"] = threshold
    out["move_minus_threshold"] = move - threshold
    return out


def generate_signals(df, h, k, n, hold_max):
    ind = indicators(df, h, k, n, hold_max)
    bar_idx = ind["bar_idx_in_day"]

    # Condición evaluada al CIERRE de la barra h (h horas tras la apertura de la sesión)
    breakout = (bar_idx == h) & (ind["move"] > ind["threshold"]) & ind["atr"].notna()

    # "Entrar en la barra siguiente": desplazamos la señal una barra hacia adelante
    # (shift(1), no shift(-1)) y verificamos que efectivamente caiga en la barra h+1
    # de esa misma sesión, para evitar que el desplazamiento arrastre la señal
    # de la última barra de un día a la primera barra del día siguiente.
    entries = breakout.shift(1, fill_value=False) & (bar_idx == h + 1)

    # Salida: última barra de la sesión, o hold_max barras tras la entrada
    # (que ocurre en la barra h+1), lo que llegue antes.
    last_session_idx = SESSION_HOURS - 1
    exit_idx = min(last_session_idx, h + hold_max)
    exits = bar_idx == exit_idx

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits