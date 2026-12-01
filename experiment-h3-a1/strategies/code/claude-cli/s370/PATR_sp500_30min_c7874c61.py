import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_bars": (2, 6, "int"),
    "k_sigma": (0.5, 2.5, "float"),
    "vol_win": (10, 60, "int"),
    "vol_med": (10, 60, "int"),
    "ma_trend": (20, 100, "int"),
}


def _session_close_return(close, close_bars):
    # retorno acumulado de las ultimas close_bars barras, usando solo datos pasados
    return close / close.shift(close_bars) - 1.0


def indicators(df, close_bars, k_sigma, vol_win, vol_med, ma_trend):
    close = df["close"]
    volume = df["volume"]

    close_ret = _session_close_return(close, close_bars)

    # desviacion tipica de ese mismo retorno de close_bars barras, sobre una ventana historica
    roll_std = close_ret.rolling(vol_win, min_periods=max(5, vol_win // 3)).std()

    # z-score de la caida de cierre, normalizado por volatilidad reciente
    z_close = close_ret / roll_std.replace(0.0, np.nan)

    vol_median = volume.rolling(vol_med, min_periods=max(5, vol_med // 3)).median()
    vol_ratio = volume / vol_median.replace(0.0, np.nan)

    sma_trend = close.rolling(ma_trend, min_periods=max(5, ma_trend // 3)).mean()
    trend_ratio = close / sma_trend - 1.0

    out = pd.DataFrame(
        {
            "close_ret": close_ret,
            "roll_std": roll_std,
            "z_close": z_close,
            "vol_ratio": vol_ratio,
            "sma_trend": sma_trend,
            "trend_ratio": trend_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_bars, k_sigma, vol_win, vol_med, ma_trend):
    close = df["close"]
    ind = indicators(df, close_bars, k_sigma, vol_win, vol_med, ma_trend)

    z_close = ind["z_close"]
    vol_ratio = ind["vol_ratio"]
    trend_ratio = ind["trend_ratio"]

    # Condiciones de entrada (todas sobre barra ya cerrada, sin mirar al futuro):
    # 1) caida anormal concentrada: z muy negativo
    cond_drop = z_close < -k_sigma
    # 2) volumen por encima de su mediana reciente (flujo forzado, no mercado vacio)
    cond_vol = vol_ratio > 1.0
    # 3) regimen alcista de fondo: precio por encima de su SMA de tendencia
    cond_trend = trend_ratio > 0.0

    entries = (cond_drop & cond_vol & cond_trend).fillna(False)

    # Salida anticipada: recuperacion del nivel de close_bars barras atras
    # (nivel que precedio a la caida de cierre), usando solo info disponible
    ref_level = close.shift(close_bars)
    recovered = close >= ref_level
    exits = recovered.fillna(False)

    return entries, exits