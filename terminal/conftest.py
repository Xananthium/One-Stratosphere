"""Isolate the server tests from local configuration, hardware and the network."""
import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _no_language_of_the_box():
    """The draft vocabulary follows the computer's languages (strata_control/drafting.py auto_vocab): a test that starts the drafter must not depend on the language, regional format or keyboards of the
    box it runs on (a Windows PC with a Slovenian keyboard layout, a Russian runner). Every test starts on a computer that says no language; the tests about the rule give their own signals."""
    try:
        from unittest import mock
        from strata_control import drafting
    except ImportError:
        yield
        return
    with mock.patch.object(drafting, "computer_language_signals", return_value={"ui": [], "region": [], "keyboards": []}):
        yield


_home = tempfile.mkdtemp(prefix="one-stratosphere-pytest-")
os.environ.pop("STRATA_SETTINGS_FILE", None)
os.environ["APPDATA"] = _home
os.environ["XDG_CONFIG_HOME"] = _home
os.environ["LOCALAPPDATA"] = _home
os.environ["XDG_STATE_HOME"] = _home
os.environ["XDG_DATA_HOME"] = _home

# Hide the host GPU from test processes and any children they start.
if os.name != "nt" and not os.environ.get("STRATA_TEST_REAL_NVIDIA_SMI"):
    _smi = os.path.join(_home, "no-nvidia-smi")
    os.makedirs(_smi, exist_ok=True)
    with open(os.path.join(_smi, "nvidia-smi"), "w") as _f:
        _f.write("#!/bin/sh\n# tests: no NVIDIA card can be read here (conftest.py): it answers nothing and fails, as without a loaded driver\nexit 1\n")
    os.chmod(os.path.join(_smi, "nvidia-smi"), 0o755)
    os.environ["PATH"] = _smi + os.pathsep + os.environ.get("PATH", "")

# Restrict connections and host lookups in this process. Log each allowance
# so accidental changes to test network access are visible in the summary.
import ipaddress  # noqa: E402
import socket  # noqa: E402

_reached: list = []
_allowed: list = []                                          # (test id, which allowance, the address): printed once at the end of the run
_current = {"id": "(outside a test)"}


def _allow(which: str, address) -> None:
    _allowed.append((_current["id"], which, str(address)))
_OWN_NAME = socket.gethostname().lower()                     # this computer's own name: a lookup of it is a lookup of itself (tests that read the machine's address)


def _where() -> str:
    """The innermost frame outside this file and the standard library: where the reach came from."""
    import sysconfig
    import traceback
    stdlib = sysconfig.get_paths()["stdlib"].replace("\\", "/")
    for frame in reversed(traceback.extract_stack(limit=40)):
        name = frame.filename.replace("\\", "/")
        if name.endswith("/conftest.py") or name.startswith(stdlib):
            continue
        return f"{name.rsplit('/', 1)[-1]}:{frame.lineno}"
    return "?"


def _network_allowed() -> bool:
    return os.environ.get("STRATA_TEST_ALLOW_NETWORK") == "1"


_DOC_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]


def _is_documentation(host) -> bool:
    try:
        return any(ipaddress.ip_address(str(host).strip("[]")) in net for net in _DOC_NETS)
    except ValueError:
        return False


def _is_loopback(host) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip("[]").split("%", 1)[0].lower()
    if host in ("", "localhost", "localhost.localdomain", "ip6-localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_real_connect, _real_connect_ex, _real_getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo


def _check(sock, address) -> None:
    if not isinstance(address, tuple) or getattr(sock, "family", None) not in (socket.AF_INET, socket.AF_INET6):
        return                                              # a local socket (AF_UNIX) or an address form that is not an IP one
    if _is_loopback(address[0]) or _network_allowed():
        return
    if getattr(sock, "type", None) == socket.SOCK_DGRAM:
        _allow("(a) UDP connect", f"{address[0]}:{address[1]}")
        return                                              # a UDP connect() only names the peer: it sends nothing (a test that asks which address leads out)
    if _is_documentation(address[0]):
        _allow("(c) documentation address", f"{address[0]}:{address[1]}")
        return                                              # RFC 5737 TEST-NET: reserved so that nothing answers (a test that needs an address that cannot work)
    _reached.append(f"{address[0]}:{address[1]} [{_where()}]")
    raise ConnectionRefusedError(f"a test reached the network ({address[0]}:{address[1]}): fake it, or set STRATA_TEST_ALLOW_NETWORK=1 in a live test")


def _guarded_connect(self, address):
    _check(self, address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _check(self, address)
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if str(host).lower() == _OWN_NAME and not _is_loopback(host):
        _allow("(b) own host name", host)
    if not (_is_loopback(host) or _network_allowed() or str(host).lower() == _OWN_NAME):
        _reached.append(f"{host} [{_where()}]")
        raise socket.gaierror(socket.EAI_NONAME, f"a test looked up {host}: fake it, or set STRATA_TEST_ALLOW_NETWORK=1 in a live test")
    return _real_getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
socket.getaddrinfo = _guarded_getaddrinfo


@pytest.fixture(autouse=True)
def _no_network(request):
    """Fails the test that reached for a host other than this computer (after it ran, so its own result is not hidden)."""
    del _reached[:]
    _current["id"] = request.node.nodeid
    yield
    _current["id"] = "(outside a test)"
    if _reached:
        hosts = sorted(set(_reached))
        del _reached[:]
        pytest.fail(f"{request.node.nodeid} reached the network: {', '.join(hosts)} (fake it, or set STRATA_TEST_ALLOW_NETWORK=1 in a live test)",
                    pytrace=False)


def pytest_terminal_summary(terminalreporter):
    """The allowances the guard made in this run, once: which test, which allowance, which address."""
    if not _allowed:
        return
    terminalreporter.section("network guard: allowances used")
    for test_id, which, address in sorted(set(_allowed)):
        terminalreporter.write_line(f"{test_id}   {which}   {address}")
