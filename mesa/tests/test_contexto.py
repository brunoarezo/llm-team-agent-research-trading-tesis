import threading

from mesa.contexto import ContextoMesa


def _ctx(presupuesto):
    return ContextoMesa(datos=None, clients=None, memory=None, store=None,
                        team="claude-mesa", session_number=1, presupuesto=presupuesto,
                        modo_memoria="completa", modo_debate="una_pasada", modo_stop="sin_stop",
                        market_regime=None, evaluadas=set())


def test_reserva_secuencial():
    c = _ctx(2)
    assert c.reservar_envio() == 1
    assert c.reservar_envio() == 2
    assert c.reservar_envio() is None
    assert c.envios_usados == 2 and c.envios_restantes == 0


def test_reserva_atomica_entre_hilos():
    c = _ctx(5)
    obtenidos = []
    lock = threading.Lock()

    def uno():
        n = c.reservar_envio()
        with lock:
            obtenidos.append(n)

    hilos = [threading.Thread(target=uno) for _ in range(20)]
    for h in hilos: h.start()
    for h in hilos: h.join()
    assert sorted(n for n in obtenidos if n is not None) == [1, 2, 3, 4, 5]
    assert obtenidos.count(None) == 15


def test_outcomes_en_orden_de_reserva():
    c = _ctx(3)
    for n in (1, 2, 3): c.reservar_envio()
    c.registrar_outcome(3, "c"); c.registrar_outcome(1, "a"); c.registrar_outcome(2, "b")
    assert c.outcomes == ["a", "b", "c"]


def test_registro_auditable():
    c = _ctx(1)
    c.anotar("ficha_instrumento", {"symbol": "xauusd"}, '{"ok": 1}')
    assert c.registro[0]["herramienta"] == "ficha_instrumento"
    assert c.registro[0]["args"] == {"symbol": "xauusd"}
    assert "ts" in c.registro[0]
