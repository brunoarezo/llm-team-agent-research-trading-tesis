import numpy as np
import pandas as pd

from team_agent.config.universe import UNIVERSE
from team_agent.seguimiento.descarga import SIMBOLOS_BROKER, normalizar_rates


def _rates(n: int):
    """Lo que devuelve `copy_rates_range`: un array estructurado."""
    tipo = np.dtype([("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"),
                     ("close", "<f8"), ("tick_volume", "<u8"), ("spread", "<i4"),
                     ("real_volume", "<u8")])
    base = int(pd.Timestamp("2026-05-04 00:00").timestamp())
    filas = [(base + 300 * i, 1.1, 1.2, 1.0, 1.15, 40 + i, 3, 0) for i in range(n)]
    return np.array(filas, dtype=tipo)


def test_normaliza_al_esquema_de_los_parquets():
    df = normalizar_rates(_rates(3))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "timestamp" and str(df.index.dtype) == "datetime64[us]"
    assert df.index[0] == pd.Timestamp("2026-05-04 00:00") and df.index[1] == pd.Timestamp("2026-05-04 00:05")
    assert df["volume"].dtype == "int64" and df["close"].dtype == "float64"
    assert list(df["volume"]) == [40, 41, 42]


def test_un_array_vacio_da_un_marco_vacio_con_columnas():
    df = normalizar_rates(_rates(0))
    assert df.empty and list(df.columns) == ["open", "high", "low", "close", "volume"]


def test_todo_el_universo_tiene_simbolo_del_broker():
    faltan = [i.symbol for i in UNIVERSE if i.symbol not in SIMBOLOS_BROKER]
    assert faltan == []


def test_la_ampliacion_tiene_su_simbolo_del_broker():
    from team_agent.seguimiento.descarga import SIMBOLOS_AMPLIACION

    esperado = {
        "nvda": "NVDA.NAS", "aapl": "AAPL.NAS", "msft": "MSFT.NAS", "tsla": "TSLA.NAS",
        "amzn": "AMZN.NAS", "jpm": "JPM.NYSE", "qqq": "QQQ.NAS",
        "btcusd": "BTCUSD", "ethusd": "ETHUSD", "xrpusd": "XRPUSD", "ltcusd": "LTCUSD",
        "solusd": "SOLUSD", "bnbusd": "BNBUSD", "adausd": "ADAUSD",
        "us30": "US30", "uk100": "UK100",
    }
    assert SIMBOLOS_AMPLIACION == esperado
    assert len(SIMBOLOS_AMPLIACION) == 16
    for nuestro, broker in esperado.items():
        assert SIMBOLOS_BROKER[nuestro] == broker
