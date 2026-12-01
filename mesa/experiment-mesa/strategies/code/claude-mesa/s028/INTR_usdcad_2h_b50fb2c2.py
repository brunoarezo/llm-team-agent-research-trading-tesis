import numpy as np
import pandas as pd

PARAM_SPACE = {
    "tolerancia_suelo": (0.1, 0.6, "float"),
    "cierre_min": (0.5, 0.95, "float"),
    "tenencia": (2, 10, "int"),
}


def _broker_day(index):
    # El dia de broker arranca a las 02:00: una barra de las 00:00 pertenece
    # todavia al dia anterior.
    return (index - pd.Timedelta(hours=2)).date


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _causal_context(df):
    broker_day = pd.Series(_broker_day(df.index), index=df.index)

    # ATR de 20 barras cerradas, usando solo informacion anterior a la barra
    # de decision (se excluye la propia barra con shift(1)).
    tr = _true_range(df)
    atr20 = tr.rolling(20, min_periods=20).mean().shift(1)

    # Suelo del dia de broker: minimo de los low desde el inicio del dia
    # (02:00) hasta la barra anterior a la actual. Se excluye la barra en
    # curso con shift(1) dentro de cada grupo de dia.
    low_shifted = df["low"].groupby(broker_day).shift(1)
    suelo_dia = low_shifted.groupby(broker_day).cummin()

    # Cantidad de barras ya cerradas del dia antes de la barra actual.
    bars_before = df.groupby(broker_day).cumcount()

    return broker_day, atr20, suelo_dia, bars_before


def indicators(df, tolerancia_suelo, cierre_min, tenencia):
    broker_day, atr20, suelo_dia, bars_before = _causal_context(df)

    rng = df["high"] - df["low"]
    # Posicion del cierre dentro del rango de la propia barra (0 = toca el
    # low, 1 = toca el high). Con rango nulo se define en 1 (cierre=high=low).
    cierre_rel = np.where(rng > 0, (df["close"] - df["low"]) / rng.replace(0, np.nan), 1.0)
    cierre_rel = pd.Series(cierre_rel, index=df.index).fillna(1.0)

    umbral_suelo = suelo_dia + tolerancia_suelo * atr20
    distancia_suelo_atr = (df["low"] - suelo_dia) / atr20.replace(0, np.nan)
    umbral_cierre_min = pd.Series(cierre_min, index=df.index)
    horizonte_tenencia = pd.Series(float(tenencia), index=df.index)

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "suelo_dia": suelo_dia,
            "umbral_suelo": umbral_suelo,
            "distancia_suelo_atr": distancia_suelo_atr,
            "cierre_rel": cierre_rel,
            "umbral_cierre_min": umbral_cierre_min,
            "bars_before": bars_before,
            "horizonte_tenencia": horizonte_tenencia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, tolerancia_suelo, cierre_min, tenencia):
    ind = indicators(df, tolerancia_suelo, cierre_min, tenencia)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hours = df.index.hour
    decision_hours = {14, 16, 18, 20}

    low = df["low"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    suelo_dia = ind["suelo_dia"].to_numpy(dtype=float)
    atr20 = ind["atr20"].to_numpy(dtype=float)
    bars_before = ind["bars_before"].to_numpy()
    cierre_rel = ind["cierre_rel"].to_numpy(dtype=float)

    in_position = False
    pending_exit_next = False
    entry_low = np.nan
    target = np.inf
    bars_held = 0

    for i in range(n):
        if pending_exit_next:
            exits[i] = True
            in_position = False
            pending_exit_next = False
            entry_low = np.nan
            target = np.inf
            bars_held = 0
            continue

        if in_position:
            bars_held += 1
            exit_now = False
            if close[i] > target:
                exit_now = True
            elif close[i] < entry_low:
                exit_now = True
            elif bars_held >= tenencia:
                exit_now = True

            if exit_now:
                if hours[i] == 0:
                    # La salida cae en la barra de 00:00: se liquida en la
                    # siguiente barra (02:00).
                    pending_exit_next = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_low = np.nan
                    target = np.inf
                    bars_held = 0
            continue

        # Sin posicion: evaluar entrada solo en barras de decision.
        if hours[i] not in decision_hours:
            continue
        if bars_before[i] < 3:
            continue
        if np.isnan(suelo_dia[i]) or np.isnan(atr20[i]):
            continue

        rng_i = high[i] - low[i]
        if rng_i <= 0:
            continue

        cond1 = low[i] <= suelo_dia[i] + tolerancia_suelo * atr20[i]
        cond2 = close[i] > suelo_dia[i]
        cond3 = cierre_rel[i] >= cierre_min

        if cond1 and cond2 and cond3:
            entries[i] = True
            in_position = True
            entry_low = low[i]
            bars_held = 0
            if i >= 2:
                target = max(high[i - 1], high[i - 2])
            else:
                target = np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s