import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Estacionalidad intradía por posición relativa en la sesión
# (megacap de semiconductores) - compra en tramo de absorción de rebalanceo
# ---------------------------------------------------------------------------
#
# Lógica:
#   - Cada barra de 1h se etiqueta con una "fracción de sesión" (frac), que
#     mide cuánto tiempo ha transcurrido desde la apertura de ESA sesión,
#     relativo a una duración de sesión fija (session_hours). Es puramente
#     causal: solo usa la hora de la primera barra del día (ya ocurrida) y
#     la hora de la barra actual.
#   - Se busca la primera barra del día cuya frac cruce frac_entrada. Si en
#     ese instante el retorno acumulado desde la apertura de la sesión es
#     suficientemente negativo (más negativo que -r_entry * ATR diario
#     promedio, calculado SOLO con días anteriores), se entra largo.
#   - Se sale cuando frac alcanza 1 (fin de sesión) o cuando el retorno no
#     realizado desde la entrada supera +g_exit * ATR diario promedio.
#   - Nunca se mantiene posición de un día para otro: al cambiar de día se
#     resetea el estado.

PARAM_SPACE = {
    "frac_entrada": (0.35, 0.9, "float"),   # posición relativa dentro de la sesión para evaluar entrada
    "r_entry": (0.1, 1.5, "float"),         # umbral de debilidad previa (x ATR diario)
    "g_exit": (0.1, 2.0, "float"),          # objetivo de ganancia (x ATR diario)
    "atr_period": (5, 30, "int"),           # ventana (en días) del ATR diario promedio
    "session_hours": (4.0, 8.0, "float"),   # duración asumida de la sesión regular, en horas
}


def _session_building_blocks(df, session_hours, atr_period):
    """Construye los bloques causales reutilizados por indicators() y generate_signals()."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    date_key = pd.Series(df.index.date, index=df.index)

    # --- fracción de sesión (puramente causal: solo hora de 1ra barra + hora actual) ---
    idx_series = pd.Series(df.index, index=df.index)
    session_open_time = idx_series.groupby(date_key).transform("first")
    elapsed_hours = (idx_series - session_open_time).dt.total_seconds() / 3600.0
    frac = (elapsed_hours / session_hours).clip(upper=1.0)

    # --- precio de apertura de la sesión (ya conocido desde la 1ra barra) y retorno desde ahí ---
    session_open_price = open_.groupby(date_key).transform("first")
    ret_from_open = close - session_open_price

    # --- ATR diario promedio, calculado SOLO con días anteriores (shift(1)) ---
    daily_high = high.groupby(date_key).max()
    daily_low = low.groupby(date_key).min()
    daily_close = close.groupby(date_key).last()
    prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close).abs()
    tr3 = (daily_low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_daily = true_range.rolling(atr_period, min_periods=atr_period).mean()
    atr_daily_shifted = atr_daily.shift(1)  # disponible ANTES de operar el día d

    atr_mapped = date_key.map(atr_daily_shifted)
    atr_mapped.index = df.index

    return date_key, frac, ret_from_open, atr_mapped


def indicators(df, frac_entrada, r_entry, g_exit, atr_period, session_hours):
    _, frac, ret_from_open, atr_mapped = _session_building_blocks(
        df, session_hours, atr_period
    )

    out = pd.DataFrame(index=df.index)
    out["frac_sesion"] = frac
    out["ret_desde_apertura"] = ret_from_open
    out["atr_diario_prom"] = atr_mapped
    out["umbral_entrada"] = -r_entry * out["atr_diario_prom"]
    out["umbral_salida"] = g_exit * out["atr_diario_prom"]
    return out


def generate_signals(df, frac_entrada, r_entry, g_exit, atr_period, session_hours):
    date_key, frac, ret_from_open, atr_mapped = _session_building_blocks(
        df, session_hours, atr_period
    )
    close = df["close"]

    n = len(df)
    frac_v = frac.to_numpy()
    ret_v = ret_from_open.to_numpy()
    atr_v = atr_mapped.to_numpy()
    close_v = close.to_numpy()
    date_v = date_key.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    current_date = None
    evaluated_today = False  # ya se evaluó el cruce de frac_entrada en el día actual

    for i in range(n):
        d = date_v[i]
        if d != current_date:
            # nuevo día de sesión: nunca se arrastra posición entre días
            current_date = d
            in_position = False
            entry_price = np.nan
            evaluated_today = False

        atr = atr_v[i]
        f = frac_v[i]

        if in_position:
            unreal = close_v[i] - entry_price
            if f >= 1.0 - 1e-9:
                exits[i] = True
                in_position = False
                entry_price = np.nan
            elif not np.isnan(atr) and unreal > g_exit * atr:
                exits[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if (not evaluated_today) and f >= frac_entrada and not np.isnan(atr):
                evaluated_today = True
                if ret_v[i] < -r_entry * atr:
                    entries[i] = True
                    in_position = True
                    entry_price = close_v[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits