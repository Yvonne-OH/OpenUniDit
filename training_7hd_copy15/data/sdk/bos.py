"""Bounded, read-only BOS ranges with client-scoped public/private routing."""
from collections import OrderedDict
from dataclasses import dataclass
import ipaddress
import json
import logging
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace
from urllib.parse import urlsplit


@dataclass(frozen=True)
class BosConfig:
    endpoint: str = 'https://bj.bcebos.com'
    route: str = 'public'
    connect_ip: str | None = None
    tcp_mss: int | None = None
    path_style: bool = False
    timeout: float = 20.0
    max_range_bytes: int = 64 * 2**20
    url_cache_size: int = 128

    def __post_init__(self):
        url = urlsplit(self.endpoint)
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment or url.path not in ('', '/'):
            raise ValueError('Invalid BOS endpoint')
        if self.route not in ('public', 'private'):
            raise ValueError('route must be public or private')
        if self.route == 'public' and url.scheme != 'https':
            raise ValueError('Public BOS requires HTTPS')
        if self.connect_ip:
            self.check_peer(self.connect_ip)
        if self.tcp_mss is not None and not 536 <= self.tcp_mss <= 65535:
            raise ValueError('Invalid TCP MSS')
        if self.timeout <= 0 or self.max_range_bytes <= 0 or self.url_cache_size <= 0:
            raise ValueError('Limits must be positive')

    def check_peer(self, address):
        ip = ipaddress.ip_address(address)
        private = ip.is_private or (ip.version == 4 and ip in ipaddress.ip_network('100.64.0.0/10'))
        valid = ip.is_global if self.route == 'public' else private and not (ip.is_loopback or ip.is_unspecified or ip.is_multicast)
        if not valid:
            raise ValueError('BOS peer rejected by route policy')
        if self.connect_ip and ip != ipaddress.ip_address(self.connect_ip):
            raise ValueError('BOS peer differs from configured IP')

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))


class BosReadError(IOError):
    """Safe exception: never include signed URLs or SDK exception text."""
    def __init__(self, code, status_code=None):
        super().__init__(code)
        self.code = code
        self.status_code = status_code


def error_record(exc):
    return {'type': type(exc).__name__, 'status': getattr(exc, 'status_code', None),
            'code': getattr(exc, 'code', None)}


def parse_uri(uri):
    if not uri.startswith('bos://'):
        raise ValueError('Expected bos://bucket/key')
    parts = uri[6:].split('/', 1)
    if len(parts) != 2 or not all(parts):
        raise ValueError('Expected bos://bucket/key')
    return parts


def _adapter(config, peers):
    from requests.adapters import HTTPAdapter
    from urllib3.connection import HTTPConnection, HTTPSConnection
    from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
    from urllib3.util.connection import create_connection

    class RoutedConnection:
        def _new_conn(self):
            # Keep self.host unchanged: signing Host, TLS SNI and certificate
            # verification still use the endpoint hostname, not the pinned IP.
            sock = create_connection((config.connect_ip or self._dns_host, self.port),
                                     self.timeout, source_address=self.source_address,
                                     socket_options=self.socket_options)
            try:
                peer, port = sock.getpeername()[:2]
                config.check_peer(peer)
                mss = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG)
                peers.add((peer, port, mss))
                return sock
            except Exception:
                sock.close()
                raise

    class RoutedHTTP(RoutedConnection, HTTPConnection):
        pass

    class RoutedHTTPS(RoutedConnection, HTTPSConnection):
        pass

    class HTTPPool(HTTPConnectionPool):
        ConnectionCls = RoutedHTTP

    class HTTPSPool(HTTPSConnectionPool):
        ConnectionCls = RoutedHTTPS

    class Adapter(HTTPAdapter):
        def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
            options = list(HTTPConnection.default_socket_options)
            if config.tcp_mss:
                options.append((socket.IPPROTO_TCP, socket.TCP_MAXSEG, config.tcp_mss))
            super().init_poolmanager(connections, maxsize, block, socket_options=options, **kwargs)
            # Own mapping: never mutate urllib3's module-level pool registry.
            self.poolmanager.pool_classes_by_scheme = {'http': HTTPPool, 'https': HTTPSPool}

    return Adapter(pool_connections=8, pool_maxsize=1, max_retries=0, pool_block=True)


class BosReader:
    """Create one reader per worker/thread, AFTER fork; use close/context manager.

    Socket timeout bounds inactivity, not a whole-request wall-clock deadline.
    No automatic retry, proxy, redirect, or public/private route fallback.
    """
    def __init__(self, credentials, config=None):
        import requests
        from baidubce.auth.bce_credentials import BceCredentials
        from baidubce.bce_client_configuration import BceClientConfiguration
        from baidubce.services.bos.bos_client import BosClient
        self.config = config or BosConfig()
        value = json.loads(Path(credentials).read_text())
        ak, sk = value.get('ak') or value.get('accesskey'), value.get('sk') or value.get('secretkey')
        if not ak or not sk:
            raise ValueError('Credential JSON needs ak/sk or accesskey/secretkey')
        logging.getLogger('baidubce').setLevel(logging.CRITICAL)
        cfg = BceClientConfiguration(credentials=BceCredentials(ak, sk), endpoint=self.config.endpoint)
        cfg.path_style_enable = self.config.path_style
        cfg.security_token = value.get('security_token') or value.get('session_token') or value.get('sessionToken')
        self._signer = BosClient(cfg)  # signing only; all network IO uses our session
        self._urls = OrderedDict()
        self._peers = set()
        self._pid = os.getpid()
        self._session = requests.Session()
        self._session.trust_env = False
        self._session.mount('https://', _adapter(self.config, self._peers))
        self._session.mount('http://', _adapter(self.config, self._peers))

    def _url(self, bucket, key, method):
        ident = (bucket, key, method)
        now = time.monotonic()
        cached = self._urls.get(ident)
        if cached is None or cached[1] <= now:
            value = self._signer.generate_pre_signed_url(bucket, key, expiration_in_seconds=3600,
                                                        protocol=urlsplit(self.config.endpoint).scheme,
                                                        httpmethod=method.encode("ascii"))
            if isinstance(value, bytes):
                value = value.decode()
            cached = self._urls[ident] = (value, now + 3300)
        self._urls.move_to_end(ident)
        while len(self._urls) > self.config.url_cache_size:
            self._urls.popitem(last=False)
        return cached[0]

    def _request(self, method, bucket, key, headers=None):
        if os.getpid() != self._pid:
            raise BosReadError('CreateReaderAfterFork')
        return self._session.request(method, self._url(bucket, key, method), headers=headers,
                                     timeout=self.config.timeout, stream=True, allow_redirects=False)

    def size(self, bucket, key):
        try:
            with self._request('HEAD', bucket, key) as response:
                if response.status_code != 200:
                    raise BosReadError('HeadStatus', response.status_code)
                return int(response.headers['Content-Length'])
        except BosReadError:
            raise
        except Exception as exc:
            raise BosReadError(type(exc).__name__) from None

    def get_object_meta_data(self, bucket, key):
        """Small compatibility shim for the benchmark metadata preparation."""
        return SimpleNamespace(metadata=SimpleNamespace(content_length=self.size(bucket, key)))

    def read_range(self, bucket, key, start, size):
        if not isinstance(start, int) or not isinstance(size, int) or start < 0 or not 0 < size <= self.config.max_range_bytes:
            raise ValueError('Invalid or oversized range')
        end = start + size - 1
        try:
            with self._request('GET', bucket, key, {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}) as response:
                if response.status_code != 206:
                    raise BosReadError('RangeStatus', response.status_code)
                value = response.headers.get('Content-Range', '')
                prefix = f'bytes {start}-{end}/'
                if not value.startswith(prefix) or not value[len(prefix):].isdigit() or int(value[len(prefix):]) <= end:
                    raise BosReadError('ContentRangeMismatch')
                if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                    raise BosReadError('EncodedRangeRejected')
                blob = response.raw.read(size + 1)
                if len(blob) != size:
                    raise BosReadError('RangeLengthMismatch')
                return blob
        except BosReadError:
            raise
        except Exception as exc:
            raise BosReadError(type(exc).__name__) from None

    def evidence(self):
        return [dict(peer_ip=p, port=port, effective_mss=mss) for p, port, mss in sorted(self._peers)]

    def close(self):
        self._session.close()
        self._urls.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def client(credentials, config=None):
    return BosReader(credentials, config)


def fetch(reader, bucket, key, start, size):
    return reader.read_range(bucket, key, start, size)
