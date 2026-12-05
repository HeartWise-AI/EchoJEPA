# tests/utils/test_certifi_emsign_trust.py

"""The certifi bundle pinned in uv.lock must not trust the compromised emSign intermediates.

`uv sync` installs that pin. Hugging Face loads (`AutoModel` / `AutoTokenizer`) and S3 reads
(`boto3`) verify TLS with it: httpx via `create_ssl_context(verify=True)`, and urllib3 via
`load_verify_locations` of `certifi.where()`. These tests materialize that exact bundle and
require it to reject published chains that terminate at emSign ECC Root CA - G3, including a
key-rollover chain. They fail while that root is still a trust anchor.
"""

import hashlib
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "uv.lock"
CHAINS = Path(__file__).resolve().parent / "fixtures" / "emsign_chains"
COMPROMISED = CHAINS / "compromised"
AAA = CHAINS / "aaa"


def _locked_certifi():
    with LOCK.open("rb") as handle:
        packages = tomllib.load(handle)["package"]
    for package in packages:
        if package["name"] == "certifi":
            digest = package["sdist"]["hash"]
            if not digest.startswith("sha256:"):
                raise AssertionError(f"unexpected certifi sdist hash {digest}")
            return package["version"], package["sdist"]["url"], digest.split(":", 1)[1]
    raise AssertionError("uv.lock has no certifi package")


def _materialize_bundle():
    version, url, digest = _locked_certifi()
    cache = Path(tempfile.mkdtemp(prefix="certifi-lock-"))
    archive = cache / "certifi.tar.gz"
    with urllib.request.urlopen(url) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise AssertionError("certifi sdist from uv.lock did not match its recorded hash")
    archive.write_bytes(payload)
    with tarfile.open(archive) as tar:
        tar.extractall(cache, filter="data")
    package_dir = next(cache.glob("certifi-*"))
    if str(package_dir) not in sys.path:
        sys.path.insert(0, str(package_dir))
    for name in ("certifi", "requests", "requests.certs", "requests.utils"):
        sys.modules.pop(name, None)
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        os.environ.pop(key, None)
    import certifi

    bundle = Path(certifi.where())
    if not bundle.is_file():
        raise AssertionError(f"locked certifi {version} did not produce a CA bundle")
    return version, bundle, cache


def _certificate_count(bundle):
    return bundle.read_text().count("-----BEGIN CERTIFICATE-----")


def _httpx_context(cafile):
    import httpx

    if cafile is None:
        context = httpx.create_ssl_context(verify=True)
    else:
        context = httpx.create_ssl_context(verify=ssl.create_default_context(cafile=str(cafile)))
    if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
        raise AssertionError("httpx SSL context does not require a verified hostname")
    return context


def _urllib3_context(cafile):
    from urllib3.util.ssl_ import create_urllib3_context

    context = create_urllib3_context()
    context.load_verify_locations(cafile=str(cafile))
    if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
        raise AssertionError("urllib3 SSL context does not require a verified hostname")
    return context


def _leaf_hostname(chain):
    text = subprocess.check_output(
        ["openssl", "x509", "-in", str(chain), "-noout", "-ext", "subjectAltName"],
        text=True,
    )
    for part in text.replace(",", " ").split():
        if part.startswith("DNS:"):
            return part[4:]
    raise AssertionError(f"{chain.name} has no DNS subject alternative name")


def _openssl_trusts(bundle, chain):
    """The chain check OpenSSL runs for a TLS client (`X509_verify_cert`, purpose ssl_server)."""
    result = subprocess.run(
        [
            "openssl", "verify", "-purpose", "sslserver",
            "-verify_hostname", _leaf_hostname(chain),
            "-CAfile", str(bundle),
            "-untrusted", str(chain),
            str(chain),
        ],
        capture_output=True, text=True,
    )
    return result.returncode == 0, (result.stdout + result.stderr).strip()


def _issue(directory, hostname):
    key = directory / "key.pem"
    cert = directory / "cert.pem"
    ca_key = directory / "ca-key.pem"
    ca_cert = directory / "ca.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(ca_key),
         "-out", str(ca_cert), "-days", "1", "-subj", "/CN=control-ca"],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key),
         "-out", str(directory / "csr.pem"), "-subj", f"/CN={hostname}",
         "-addext", f"subjectAltName=DNS:{hostname}"],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["openssl", "x509", "-req", "-in", str(directory / "csr.pem"), "-CA", str(ca_cert),
         "-CAkey", str(ca_key), "-CAcreateserial", "-out", str(cert), "-days", "1",
         "-copy_extensions", "copy"],
        check=True, capture_output=True,
    )
    return cert, key, ca_cert


def _handshake(context, cert, key, hostname):
    port = []
    errors = []

    def serve():
        server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server.load_cert_chain(certfile=str(cert), keyfile=str(key))
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port.append(sock.getsockname()[1])
        try:
            connection, _ = sock.accept()
            try:
                tls = server.wrap_socket(connection, server_side=True)
                tls.recv(8)
                tls.close()
            except ssl.SSLError as exc:
                errors.append(exc)
        finally:
            sock.close()

    thread = threading.Thread(target=serve)
    thread.start()
    while not port and thread.is_alive():
        thread.join(0.01)
    raw = socket.create_connection(("127.0.0.1", port[0]))
    try:
        tls = context.wrap_socket(raw, server_hostname=hostname)
        tls.close()
    finally:
        thread.join()
    return errors


class CertifiEmsignTrustTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.version, cls.bundle, cls._cache = _materialize_bundle()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._cache, ignore_errors=True)

    def test_locked_bundle_is_the_httpx_and_urllib3_trust_store(self):
        import certifi
        from requests.certs import where as requests_where

        self.assertEqual(Path(certifi.where()), self.bundle)
        self.assertEqual(Path(requests_where()), self.bundle)
        anchors = _certificate_count(self.bundle)
        self.assertEqual(_httpx_context(None).cert_store_stats()["x509_ca"], anchors)
        self.assertEqual(_urllib3_context(self.bundle).cert_store_stats()["x509_ca"], anchors)

    def test_locked_bundle_rejects_compromised_emsign_chains(self):
        chains = sorted(COMPROMISED.glob("*.pem"))
        self.assertGreaterEqual(len(chains), 8)
        trusted = []
        for chain in chains:
            accepted, detail = _openssl_trusts(self.bundle, chain)
            if accepted:
                trusted.append(f"{chain.name}: {detail}")
        self.assertFalse(
            trusted,
            f"certifi {self.version} still trusts compromised emSign chains:\n" + "\n".join(trusted),
        )

    def test_aaa_cross_sign_is_not_a_trust_anchor_in_this_bundle(self):
        chain = AAA / "dv-g3b-aaa-emudhra.we-have-a-problem.com.pem"
        accepted, detail = _openssl_trusts(self.bundle, chain)
        self.assertFalse(accepted, detail)

    def test_contexts_still_verify_ordinary_chains(self):
        hostname = "control.invalid"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cert, key, ca_cert = _issue(directory, hostname)
            augmented = directory / "bundle.pem"
            augmented.write_bytes(self.bundle.read_bytes() + b"\n" + ca_cert.read_bytes())
            for context in (_httpx_context(augmented), _urllib3_context(augmented)):
                _handshake(context, cert, key, hostname)
            for context in (_httpx_context(self.bundle), _urllib3_context(self.bundle)):
                with self.assertRaises(ssl.SSLCertVerificationError):
                    _handshake(context, cert, key, hostname)
