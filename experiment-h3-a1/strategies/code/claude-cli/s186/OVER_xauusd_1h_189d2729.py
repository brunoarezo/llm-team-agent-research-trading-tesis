import pandas as pd
import numpy as np
import math

# Definición estructural de la sesión americana (hora en el índice de df,
# se asume horario consistente con el proveedor de datos, tipo UTC).
# No es un parámetro libre: es la definición de calendario de la sesión,
# no una magnitud continua a optimizar.
AMERICAN_OPEN_HOUR = 13   # apertura de sesión americana
AMERICAN_CLOSE_HOUR = 21  # cierre de sesión americana

PARAM_SPACE = {
    "n": (5, 30, "int"),            # nº de sesiones/barras para std de retornos y ATR
    "k": (0.5, 2.5, "float"),       # múltiplo de la desviación estándar de sesión
    "range_frac": (0.15, 0.5, "float"),  # fracción del rango que define el "tercio inferior"
    "hold_bars": (4, 16, "int"),    # barras de tenencia nocturna fija
    "stop_atr": (0.5, 3.5, "float"),     # múltiplo de ATR para el stop
}


def indicators(df, n, k, range_frac, hold_bars, stop_atr):
    hour = df.index.hour

    is_open_bar = (hour == AMERICAN_OPEN_HOUR)
    is_close_bar = (hour == AMERICAN_CLOSE_HOUR)

    # Precio de apertura de la sesión americana propagado de forma causal
    # (solo hacia adelante, con el último valor ya conocido).
    open_marker = df["open"].where(is_open_bar)
    session_open_price = open_marker.ffill()

    # Retorno acumulado de la sesión americana en cada barra, respecto a la
    # última apertura americana conocida.
    session_return = (df["close"] - session_open_price) / session_open_price

    # Serie compacta con el retorno de sesión SOLO en las barras de cierre
    # americano, para poder calcular la desviación estándar entre sesiones.
    close_session_return = session_return.where(is_close_bar)
    compact = close_session_return.dropna()

    # Desviación estándar de las últimas n sesiones PREVIAS (shift(1) excluye
    # la sesión actual de su propio umbral) y se propaga de forma causal.
    compact_std_prior = compact.rolling(n, min_periods=n).std().shift(1)
    sess_ret_std_prior = compact_std_prior.reindex(df.index).ffill()

    threshold = -k * sess_ret_std_prior

    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    lower_zone_level = df["low"] + range_frac * bar_range
    close_in_lower_zone = df["close"] <= lower_zone_level

    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(n, min_periods=n).mean()

    weak_close_condition = (session_return < threshold) & is_close_bar
    lower_zone_condition = close_in_lower_zone & is_close_bar
    setup = weak_close_condition & lower_zone_condition

    out = pd.DataFrame(index=df.index)
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["session_open_price"] = session_open_price
    out["session_return"] = session_return
    out["sess_ret_std_prior"] = sess_ret_std_prior
    out["threshold"] = threshold
    out["lower_zone_level"] = lower_zone_level
    out["atr"] = atr
    out["setup"] = setup
    return out


def generate_signals(df, n, k, range_frac, hold_bars, stop_atr):
    ind = indicators(df, n, k, range_frac, hold_bars, stop_atr)

    # La condición se evalúa sobre la barra de cierre americano (ya cerrada);
    # la entrada se materializa en la apertura de la barra siguiente.
    potential_entry = ind["setup"].shift(1).fillna(False).astype(bool)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low_vals = df["low"].values
    open_vals = df["open"].values
    atr_vals = ind["atr"].values
    potential_entry_vals = potential_entry.values

    in_position = False
    stop_level = -np.inf
    bars_in_trade = 0

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1

            # Salida por stop: el precio cae más de stop_atr * ATR desde la entrada.
            if low_vals[i] <= stop_level:
                exits.iloc[i] = True
                in_position = False
                continue

            # Salida por tenencia nocturna fija (hold_bars barras tras la entrada).
            if bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                continue
        else:
            if potential_entry_vals[i] and not math.isnan(open_vals[i]):
                atr_ref = atr_vals[i - 1] if i > 0 else atr_vals[i]
                if not math.isnan(atr_ref) and atr_ref > 0:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = open_vals[i]
                    stop_level = entry_price - stop_atr * atr_ref
                    bars_in_trade = 0

    return entries, exits