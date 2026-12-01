import io
import hashlib
from PIL import Image
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from data.sdk.bos import BosConfig, BosReader, BosReadError, parse_uri
from data.sdk import benchmark


class Response:
    def __init__(self, status=206, value=b'abcd', content_range='bytes 8-11/100'):
        self.status_code = status
        self.headers = {'Content-Range': content_range}
        self.raw = io.BytesIO(value)
    def __enter__(self): return self
    def __exit__(self, *_): self.raw.close()


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cred = Path(self.temp.name) / 'credential.json'
        self.cred.write_text(json.dumps({'ak':'test-only', 'sk':'not-a-real-secret'}))
    def tearDown(self): self.temp.cleanup()
    def reader(self, config=None):
        r = BosReader(self.cred, config)
        self.addCleanup(r.close)
        return r
    def test_route_policy(self):
        with self.assertRaises(ValueError): BosConfig(connect_ip='10.40.0.3')
        with self.assertRaises(ValueError): BosConfig(route='private', connect_ip='8.8.8.8')
        with self.assertRaises(ValueError): BosConfig(endpoint='http://bj.bcebos.com')
        for ip in ['127.0.0.1', '0.0.0.0', '224.0.0.1']:
            with self.assertRaises(ValueError): BosConfig(route='private', connect_ip=ip)
        BosConfig(route='private', connect_ip='10.40.0.3', tcp_mss=1360)
        BosConfig(route='private', endpoint='http://169.254.169.244', path_style=True)
    def test_client_isolation_and_signed_host(self):
        resolver = socket.getaddrinfo
        a = self.reader()
        b = self.reader(BosConfig(route='private', connect_ip='10.40.0.3', tcp_mss=1360))
        self.assertIs(socket.getaddrinfo, resolver)
        self.assertIsNot(a._session.adapters['https://'].poolmanager.pool_classes_by_scheme,
                         b._session.adapters['https://'].poolmanager.pool_classes_by_scheme)
        url = b._url('example', 'a.tar', 'GET')
        self.assertIn('example.bj.bcebos.com', url)
        self.assertNotIn('10.40.0.3', url)
        self.assertNotEqual(b._url('example','a.tar','HEAD'), url)
    def test_scoped_connection_and_mss(self):
        class Sock:
            closed = False
            def getpeername(self): return ('10.40.0.3',443)
            def getsockopt(self,*_): return 1360
            def close(self): self.closed = True
        sock = Sock()
        with patch('urllib3.util.connection.create_connection', return_value=sock) as connect:
            r=self.reader(BosConfig(route='private',connect_ip='10.40.0.3',tcp_mss=1360))
            pool=r._session.adapters['https://'].poolmanager.connection_from_url('https://example.bj.bcebos.com')
            conn=pool._new_conn()
            self.assertIs(conn._new_conn(),sock)
            self.assertEqual(connect.call_args.args[0],('10.40.0.3',443))
            self.assertEqual(conn.host,'example.bj.bcebos.com')
            self.assertIn((socket.IPPROTO_TCP,socket.TCP_MAXSEG,1360),conn.socket_options)
            public=self.reader()
            public_conn=public._session.adapters['https://'].poolmanager.connection_from_url('https://example.bj.bcebos.com')._new_conn()
            with self.assertRaises(ValueError): public_conn._new_conn()
            self.assertTrue(sock.closed)
    def test_ranges(self):
        r=self.reader()
        with patch.object(r,'_request',return_value=Response()):
            self.assertEqual(r.read_range('b','k',8,4), b'abcd')
        for response in [Response(200),Response(value=b'abc'),Response(value=b'abcde'),
                         Response(content_range='bytes 0-3/100'),Response(content_range='bytes 8-11/9')]:
            with patch.object(r,'_request',return_value=response):
                with self.assertRaises(BosReadError):r.read_range('b','k',8,4)
        for start,size in [(-1,1),(0,0),(0,100*2**20)]:
            with self.assertRaises(ValueError):r.read_range('b','k',start,size)
    def test_exception_redaction(self):
        r=self.reader()
        with patch.object(r,'_request',side_effect=RuntimeError('secret-signed-url')):
            try:r.read_range('b','k',0,4)
            except BosReadError as exc:
                self.assertNotIn('secret',str(exc));self.assertTrue(exc.__suppress_context__)
            else:self.fail('Expected failure')
    def test_cache_and_expiry(self):
        r=self.reader(BosConfig(url_cache_size=2))
        with patch.object(r._signer,'generate_pre_signed_url',return_value=b'https://example.com') as sign:
            r._url('b','1','GET');r._url('b','1','GET');self.assertEqual(sign.call_count,1)
            r._urls[('b','1','GET')]=('expired',0)
            r._url('b','1','GET');self.assertEqual(sign.call_count,2)
            r._url('b','2','GET');r._url('b','3','GET');self.assertEqual(len(r._urls),2)
    def test_batch_membership(self):
        rows=[{'off':i*1024+(32*2**20 if i>=150 else 0),'size':100} for i in range(300)]
        manifest={'shards':[{'bucket':'test','key':'test.tar','rows':rows}]}
        for mode in ('image','block128'):
            tasks=benchmark.tasks_from(manifest,mode)
            self.assertEqual(sorted(r['off'] for _,_,rs in tasks for r in rs),[r['off'] for r in rows])
            self.assertTrue(all(len(rs)<=128 and rs[-1]['off']+rs[-1]['size']-rs[0]['off']<=16*2**20 for _,_,rs in tasks))
    def test_decode_and_corruption(self):
        out=io.BytesIO();Image.new('RGB',(16,12),(10,20,30)).save(out,format='PNG')
        blob=out.getvalue()
        row={'off':512,'size':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'target':[8,6]}
        class Reader:
            def evidence(self):return []
        with patch.object(benchmark,'_client',Reader()),patch.object(benchmark,'fetch',return_value=blob):
            result=benchmark.request(('test','test.tar',[row]))
            self.assertTrue(result['ok']);self.assertEqual(result['images'],1)
            result=benchmark.request(('test','test.tar',[dict(row,sha256='0'*64)]))
            self.assertFalse(result['ok']);self.assertEqual(result['images'],0)
    def test_uri(self):
        self.assertEqual(parse_uri('bos://bucket/key'),['bucket','key'])
        with self.assertRaises(ValueError):parse_uri('bos://bucket')

if __name__=='__main__':unittest.main()
