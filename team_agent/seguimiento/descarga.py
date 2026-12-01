"""Barras de 5 minutos del terminal, para anexarlas al parquet del bróker.

`data/broker/*.parquet` salió del mismo terminal (IC Markets, hora bróker
= Nueva York + 7 h) vía `copy_rates`, así que se pide lo mismo y al mismo
sitio: M5 con `copy_rates_range`, entre la última barra guardada menos unos
días de solapamiento y ahora. El solapamiento no se anexa: sirve para que
`datos.anexar` detecte si el bróker revisó el histórico.

El símbolo del bróker no se adivina: se usa el mapa verificado de
`mt5.verificar.SIMBOLOS_BROKER` (decisions/0102), completado aquí con los
del universo que aún no tenían port. El bloque de la ampliación
(`SIMBOLOS_AMPLIACION`, decisions/0131) también se define aquí.
"""
from __future__ import annotations

import pandas as pd

from team_agent.mt5 import terminal
from team_agent.mt5.verificar import SIMBOLOS_BROKER as _PORTADOS

# Ampliación del universo (decisions/0131). Nombres verificados contra
# `symbols_get()` del terminal de Raw Trading (IC Markets) el 2026-09-20; las
# acciones llevan el sufijo de su bolsa y el 24h (`.NAS-24`) NO se usa: solo
# tiene historia reciente.
SIMBOLOS_AMPLIACION: dict[str, str] = {
    "nvda": "NVDA.NAS", "aapl": "AAPL.NAS", "msft": "MSFT.NAS", "tsla": "TSLA.NAS",
    "amzn": "AMZN.NAS", "jpm": "JPM.NYSE", "qqq": "QQQ.NAS",
    "btcusd": "BTCUSD", "ethusd": "ETHUSD", "xrpusd": "XRPUSD", "ltcusd": "LTCUSD",
    "solusd": "SOLUSD", "bnbusd": "BNBUSD", "adausd": "ADAUSD",
    "us30": "US30", "uk100": "UK100",
}

SIMBOLOS_BROKER: dict[str, str] = {
    **_PORTADOS,
    # Del universo (config/universe.py), sin aprobada portada todavía.
    "nzdusd": "NZDUSD",
    **SIMBOLOS_AMPLIACION,
}

SOLAPAMIENTO = pd.Timedelta(days=7)


def normalizar_rates(crudo) -> pd.DataFrame:
    """Del array de `copy_rates_*` al esquema de los parquets de `data/`.

    `time` son segundos de época en hora del servidor, sin zona: igual que los
    parquets. `tick_volume` pasa a `volume` (es lo que la ingesta original
    guardó como Up+Down) y `spread`/`real_volume` se descartan.
    """
    d = pd.DataFrame(crudo)
    if d.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    d["timestamp"] = pd.to_datetime(d["time"], unit="s").astype("datetime64[us]")
    d = d.set_index("timestamp").sort_index()
    d = d[~d.index.duplicated(keep="last")]
    salida = d[["open", "high", "low", "close"]].astype("float64")
    salida["volume"] = d["tick_volume"].astype("int64")
    return salida


def barras_m5(t: terminal.Terminal, simbolo: str, desde: pd.Timestamp,
              hasta: pd.Timestamp | None = None) -> pd.DataFrame:
    """M5 del bróker en [desde - solapamiento, hasta]. `simbolo` es el nuestro."""
    if simbolo not in SIMBOLOS_BROKER:
        raise KeyError(f"{simbolo!r} no está en SIMBOLOS_BROKER; añadirlo verificado contra symbols_get()")
    import MetaTrader5 as mt5

    hasta = hasta or pd.Timestamp.now().ceil("1D") + pd.Timedelta(days=1)
    if not mt5.initialize(path=str(t.exe)):
        raise RuntimeError(f"no se pudo inicializar el terminal {t.nombre}: {mt5.last_error()}")
    try:
        broker = SIMBOLOS_BROKER[simbolo]
        if not mt5.symbol_select(broker, True):
            raise RuntimeError(f"{simbolo}: el terminal no tiene el símbolo {broker!r}")
        crudo = mt5.copy_rates_range(broker, mt5.TIMEFRAME_M5,
                                     (desde - SOLAPAMIENTO).to_pydatetime(), hasta.to_pydatetime())
        if crudo is None:
            raise RuntimeError(f"{simbolo}: copy_rates_range falló: {mt5.last_error()}")
    finally:
        mt5.shutdown()
    return normalizar_rates(crudo)
