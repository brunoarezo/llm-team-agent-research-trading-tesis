import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),      # hora de apertura de Sídney (bar de entrada)
    "hora_cierre_us": (0, 23, "int"),    # hora de cierre de la sesión americana
    "umbral_ret": (0.1, 2.0, "float"),   # umbral en desv. estándar del retorno de sesión
    "hold_bars": (1, 12, "int"),         # barras en cartera tras la entrada
}


def _session_features(df, hora_cierre_us):
    """Construye, sin usar información futura, el nivel de cierre americano
    y el retorno/volatilidad de sesión disponibles en cada barra."""
    close = df["close"]
    hours = pd.Series(df.index.hour, index=df.index)

    mask_close_us = hours == hora_cierre_us

    # Serie "compacta": un valor por sesión, solo en las barras donde
    # realmente se imprime el cierre americano.
    compact_close = close.where(mask_close_us).dropna()

    # Retorno de sesión (cierre US vs cierre US de la sesión anterior) y su
    # desviación estándar rolling sobre las últimas 20 sesiones. Al calcular
    # esto sobre la serie compacta (y no sobre la serie completa llena de
    # NaN), cada ventana rolling contiene 20 observaciones reales, no 20
    # barras casi vacías -> evita que el z-score sea NaN siempre.
    compact_ret = compact_close.pct_change()
    compact_std = compact_ret.rolling(20).std()

    # Se llevan de vuelta al índice completo con reindex + ffill: esto solo
    # propagata hacia adelante valores ya conocidos (causal, sin lookahead).
    us_close_level = compact_close.reindex(df.index).ffill()
    session_ret = compact_ret.reindex(df.index).ffill()
    session_std = compact_std.reindex(df.index).ffill()

    # Un desplazamiento adicional de una barra garantiza que, incluso en la
    # propia barra donde se imprime el cierre US, solo se use información
    # confirmada hasta la barra anterior.
    us_close_level_avail = us_close_level.shift(1)
    session_ret_avail = session_ret.shift(1)
    session_std_avail = session_std.shift(1)

    return us_close_level_avail, session_ret_avail, session_std_avail


def indicators(df, hora_entrada, hora_cierre_us, umbral_ret, hold_bars):
    us_close_level_avail, session_ret_avail, session_std_avail = _session_features(
        df, hora_cierre_us
    )

    z_score = session_ret_avail / session_std_avail.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["us_close_level"] = us_close_level_avail
    out["session_ret"] = session_ret_avail
    out["session_ret_std20"] = session_std_avail
    out["z_score"] = z_score
    return out


def generate_signals(df, hora_entrada, hora_cierre_us, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, hora_cierre_us, umbral_ret, hold_bars)
    close = df["close"]
    hours = pd.Series(df.index.hour, index=df.index)

    is_entry_hour = hours == hora_entrada
    weak_prev_close = ind["z_score"] < -umbral_ret

    entries = (is_entry_hour & weak_prev_close).fillna(False)
    entries = entries.astype(bool)

    hold_bars_int = int(hold_bars)
    time_exit = entries.shift(hold_bars_int, fill_value=False)

    recovered = close >= ind["us_close_level"]

    exits = (time_exit | recovered).fillna(False)
    exits = exits.astype(bool)

    return entries, exits