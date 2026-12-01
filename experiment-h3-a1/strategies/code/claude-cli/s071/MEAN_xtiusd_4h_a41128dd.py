import pandas as pd

# Hora de inicio (server/UTC) de la última vela de 4h del día, asumiendo
# la rejilla estándar 00:00,04:00,08:00,12:00,16:00,20:00. Es un dato de
# calendario fijo y conocido de antemano, no información futura de precio.
FRIDAY_CLOSE_HOUR = 20

PARAM_SPACE = {
    "umbral_ret": (0.01, 0.08, "float"),   # retorno semanal mínimo (en valor absoluto) para considerar "cierre débil"
    "media_larga": (50, 300, "int"),       # media móvil de tendencia de medio plazo, en barras de 4h
    "hold_bars": (4, 24, "int"),           # barras de 4h que se mantiene la posición (≈0.7 a 4 días)
}


def indicators(df, umbral_ret, media_larga, hold_bars):
    close = df["close"]

    dow = df.index.dayofweek
    hour = df.index.hour
    is_friday_close = pd.Series((dow == 4) & (hour == FRIDAY_CLOSE_HOUR), index=df.index)

    # Cierre del viernes: solo tiene valor en la barra de cierre del viernes,
    # NaN en el resto. ffill lo propaga hacia adelante usando solo pasado.
    friday_close = close.where(is_friday_close)
    friday_close_ffill = friday_close.ffill()

    # En la propia barra de cierre del viernes, friday_close_ffill == close
    # (esta semana). shift(1) retrocede una barra y por tanto recupera el
    # valor que había ANTES de actualizarse, es decir, el cierre del
    # viernes anterior. Es un desplazamiento hacia el pasado, no lookahead.
    prev_friday_close = friday_close_ffill.shift(1)

    week_return = (close - prev_friday_close) / prev_friday_close

    trend_ma = close.rolling(window=media_larga, min_periods=media_larga).mean()

    # Nivel de referencia para la reversión: el cierre del viernes que
    # disparó la entrada, constante hasta el siguiente cierre de viernes.
    recovery_level = friday_close_ffill

    out = pd.DataFrame(index=df.index)
    out["week_return"] = week_return
    out["trend_ma"] = trend_ma
    out["prev_friday_close"] = prev_friday_close
    out["recovery_level"] = recovery_level
    out["is_friday_close"] = is_friday_close.astype(float)
    return out


def generate_signals(df, umbral_ret, media_larga, hold_bars):
    ind = indicators(df, umbral_ret, media_larga, hold_bars)
    close = df["close"]

    is_friday_close = ind["is_friday_close"] > 0.5
    week_return = ind["week_return"]
    trend_ma = ind["trend_ma"]
    recovery_level = ind["recovery_level"]

    valid = week_return.notna() & trend_ma.notna()

    entries = is_friday_close & valid & (week_return < -umbral_ret) & (close > trend_ma)
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras de 4h después de cada entrada.
    # shift(n) con n positivo mira hacia atrás en el tiempo (usa solo pasado).
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el precio recupera el cierre del viernes anterior.
    recovery_exit = (close > recovery_level) & recovery_level.notna()

    exits = (time_exit | recovery_exit).fillna(False).astype(bool)

    return entries, exits