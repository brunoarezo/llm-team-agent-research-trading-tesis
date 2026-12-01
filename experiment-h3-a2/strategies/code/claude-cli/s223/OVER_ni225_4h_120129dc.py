import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 40, "int"),
    "vol_lookback": (100, 400, "int"),
    "vol_pct": (60.0, 95.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _tokyo_hour(idx):
    # Hora local de Tokio de la MARCA PROPIA de cada barra (asumida como hora
    # de apertura de la vela, convención habitual en datos OHLCV). No depende
    # de ninguna otra fila: es una función determinista del propio timestamp,
    # conocida desde el instante en que la barra se abre.
    dt_index = pd.DatetimeIndex(idx)
    if dt_index.tz is None:
        dt_index = dt_index.tz_localize("UTC")
    tokyo = dt_index.tz_convert("Asia/Tokyo")
    return pd.Series(tokyo.hour, index=idx)


def indicators(df, vol_n, vol_lookback, vol_pct, hold_bars):
    close = df["close"]

    # Volatilidad realizada: desviación típica de retornos log de las
    # últimas vol_n barras (usa solo la barra actual y anteriores).
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    # Percentil de la vol. realizada actual dentro de las últimas
    # vol_lookback lecturas (ventana móvil, incluye la barra actual y hacia
    # atrás; nunca mira hacia adelante).
    def _pct_rank_last(window):
        last = window[-1]
        if np.isnan(last):
            return np.nan
        return 100.0 * np.mean(window <= last)

    vol_rank_pct = realized_vol.rolling(vol_lookback).apply(
        _pct_rank_last, raw=True
    )

    # Hora de Tokio de cada barra, calculada exclusivamente a partir de su
    # propia marca temporal (ningún dato de otras filas interviene).
    tokyo_hour = _tokyo_hour(df.index)

    # Barra que cierra la sesión de contado japonesa: la banda horaria de
    # 4h cuyo inicio en hora de Tokio cae en [12,16) contiene siempre el
    # cierre de las 15:00 JST, sea cual sea el desfase de la rejilla horaria
    # UTC del proveedor de datos (una rejilla de 4h siempre deja exactamente
    # una banda dentro de cualquier ventana de 4h fija). Depende solo de la
    # marca de la propia barra, no de barras futuras.
    is_session_close = (tokyo_hour >= 12) & (tokyo_hour < 16)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "realized_vol": realized_vol,
            "vol_rank_pct": vol_rank_pct,
            "tokyo_hour": tokyo_hour.astype(float),
            "is_session_close": is_session_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, vol_lookback, vol_pct, hold_bars):
    ind = indicators(df, vol_n, vol_lookback, vol_pct, hold_bars)

    # Filtro económico único: no operar cuando la volatilidad realizada está
    # en su decil superior (o por encima del percentil vol_pct elegido) de
    # las últimas vol_lookback lecturas, momento en que el hueco deja de ser
    # pago por inmediatez y pasa a ser riesgo de salto puro.
    low_vol_regime = ind["vol_rank_pct"] <= vol_pct

    entries = (ind["is_session_close"] & low_vol_regime).fillna(False)

    # Salida mecánica: cierre de la barra hold_bars posterior a la entrada
    # (por defecto 1 = la primera barra de la sesión japonesa siguiente).
    # shift hacia adelante (positivo) sobre una señal ya calculada de forma
    # causal: no introduce información futura, solo reubica en el tiempo el
    # momento de salida ya determinado por la propia entrada pasada.
    exits = entries.shift(hold_bars, fill_value=False)

    return entries, exits