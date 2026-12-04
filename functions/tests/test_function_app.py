import function_app


_BINDINGS = {f.get_function_name(): {b.type: b for b in f.get_bindings()}
             for f in function_app.app.get_functions()}


def bindings():
    return _BINDINGS


def test_trois_fonctions():
    assert set(bindings()) == {"dispatcher", "worker", "recent"}


def test_dispatcher_event_grid_vers_file():
    b = bindings()["dispatcher"]
    assert "eventGridTrigger" in b
    assert b["queue"].queue_name == "%QUEUE_NAME%" and b["queue"].connection == "STORAGE"


def test_worker_sur_la_file():
    trigger = bindings()["worker"]["queueTrigger"]
    assert trigger.queue_name == "%QUEUE_NAME%" and trigger.connection == "STORAGE"


def test_recent_route_get_anonyme():
    trigger = bindings()["recent"]["httpTrigger"]
    assert trigger.route == "recent" and [m.value if hasattr(m, "value") else m for m in trigger.methods] == ["GET"]
