import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_offset": (1, 8, "int"),
    "atr_period": (10, 40, "int"),
    "drop_cap_mult": (0.25, 3.0, "float"),
}

# Calendario fijo de la sesión regular de EE. UU. para barras de 30min.
# Esto es conocimiento de calendario (constante), no información derivada
# de los datos futuros: cualquier barra puede calcular su propia posición
# dentro de la sesión usando solo su propio timestamp.
_SESSION_OPEN_MIN = 9 * 60 + 30   # 09:30
_SESSION_CLOSE_MIN = 16 * 60      # 16:00
_BAR_MINUTES = 30
_TOTAL_BARS_NOMINAL = int((_SESSION_CLOSE_MIN - _SESSION_OPEN_MIN) / _BAR_MINUTES)  # 13


def _session_scaffold(df):
    """Construye, de forma causal, el id de sesión, la posición nominal de
    cada barra dentro de la sesión y las barras restantes hasta el cierre.
    Todo se deriva del propio timestamp de la barra y de constantes de
    calendario fijas: nunca se mira una barra futura."""
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute

    # Posición nominal dentro de la sesión (0 = primera barra del día),
    # calculada solo a partir del reloj de la propia barra.
    bar_pos = np.floor((minute_of_day - _SESSION_OPEN_MIN) / _BAR_MINUTES)
    bar_pos = pd.Series(bar_pos, index=idx).clip(lower=0)

    # Barras restantes hasta el cierre nominal de la sesión (0 = última barra).
    bars_before_close = (_TOTAL_BARS_NOMINAL - 1) - bar_pos

    # Id de sesión = fecha calendario de cada barra (solo depende de la
    # propia barra).
    session_id = pd.Series(idx.normalize(), index=idx)

    # Primera barra de la sesión: se detecta comparando con la barra ANTERIOR
    # (shift hacia atrás, información pasada, nunca futura).
    is_first_bar = session_id.ne(session_id.shift(1))

    return session_id, bar_pos, bars_before_close, is_first_bar


def indicators(df, entry_offset, atr_period, drop_cap_mult):
    session_id, bar_pos, bars_before_close, is_first_bar = _session_scaffold(df)

    # Open/close de la primera barra de la sesión, propagados hacia adelante
    # dentro de cada sesión. transform('first') toma el valor de la barra
    # cronológicamente más temprana del grupo, que siempre es igual o
    # anterior a la barra actual: no hay fuga de información futura.
    session_open = df.groupby(session_id)["open"].transform("first")
    first_close = df.groupby(session_id)["close"].transform("first")

    r_apertura = (df["close"] - first_close) / first_close
    r_dia = (df["close"] - session_open) / session_open

    first_bar_up = (first_close > session_open).astype(int)

    # ATR diario (en unidades de precio) calculado sobre barras DIARIAS,
    # usando solo sesiones ya completadas antes del día en curso.
    daily_open = df.groupby(session_id)["open"].first()
    daily_high = df.groupby(session_id)["high"].max()
    daily_low = df.groupby(session_id)["low"].min()
    daily_close = df.groupby(session_id)["close"].last()
    daily = pd.DataFrame(
        {"open": daily_open, "high": daily_high, "low": daily_low, "close": daily_close}
    ).sort_index()

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Clave: se usa el ATR de días ANTERIORES (shift(1) hacia atrás en la
    # serie diaria) para decidir dentro de la sesión de HOY. El ATR de hoy
    # (que depende del high/low de barras que aún no han ocurrido dentro de
    # la propia sesión) nunca se usa para decisiones de hoy.
    atr_daily_prior = atr_daily.shift(1)
    atr_prior_intraday = session_id.map(atr_daily_prior)

    drop_cap_frac = (drop_cap_mult * atr_prior_intraday) / session_open

    at_entry_bar = (bars_before_close == entry_offset).astype(int)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["first_close_session"] = first_close
    out["r_apertura"] = r_apertura
    out["r_dia"] = r_dia
    out["first_bar_up"] = first_bar_up
    out["bars_before_close"] = bars_before_close
    out["drop_cap_frac"] = drop_cap_frac
    out["is_first_bar"] = is_first_bar.astype(int)
    out["at_entry_bar"] = at_entry_bar
    return out


def generate_signals(df, entry_offset, atr_period, drop_cap_mult):
    ind = indicators(df, entry_offset, atr_period, drop_cap_mult)

    entries = (
        (ind["first_bar_up"] == 1)
        & (ind["r_apertura"] < 0)
        & (ind["r_dia"] > -ind["drop_cap_frac"])
        & (ind["bars_before_close"] == entry_offset)
        & (ind["is_first_bar"] == 0)
    )
    entries = entries.fillna(False)

    # Salida por calendario: última barra nominal de la sesión (bars_before_close<=0).
    # Se añade is_first_bar como red de seguridad causal (usa solo la barra
    # anterior) para garantizar que nunca queda una posición abierta si,
    # por datos irregulares, no se alcanzó bars_before_close==0 dentro del día.
    exits = (ind["bars_before_close"] <= 0) | (ind["is_first_bar"] == 1)
    exits = exits.fillna(False)

    return entries, exits