"""Real socket/isolated-decoder failure tests; local HTTP fixture, no BOS credentials."""
import hashlib,io,json,os,socket,tempfile,threading,time,unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from PIL import Image
from data.datasets.video_decode import decode_isolated


class Tests(unittest.TestCase):
    def test_network_retries_corruption_and_hard_deadline(self):
        buf=io.BytesIO();Image.new('RGB',(32,32),(10,30,90)).save(buf,format='PNG');blob=buf.getvalue()
        state={'mode':'retry','requests':0}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):
                state['requests']+=1
                if state['mode']=='stall':time.sleep(3)
                if state['mode']=='forbidden':code=403
                elif state['mode']=='retry' and state['requests']<=2:code=503
                else:code=206
                self.send_response(code)
                self.send_header('Content-Length',str(len(blob)))
                self.send_header('Content-Range',f'bytes 0-{len(blob)-1}/{len(blob)}')
                self.end_headers()
                try:self.wfile.write(blob if state['mode']!='corrupt' else b'x'*len(blob))
                except (BrokenPipeError,ConnectionResetError):pass
        server=ThreadingHTTPServer(('0.0.0.0',0),Handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        # Reach the fixture through the container's private address; public policy
        # and private loopback rejection are retained, not monkey-patched away.
        addr=socket.gethostbyname(socket.gethostname())
        old=os.environ.get('YISU_IMAGE_PERSISTENT_DECODER');os.environ['YISU_IMAGE_PERSISTENT_DECODER']='0'
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);cred=root/'test.json';cred.write_text(json.dumps({'ak':'fake-only','sk':'fake-only'}))
                runtime={'credentials_file':str(cred),'connection':{'endpoint':f'http://{addr}:{server.server_port}','route':'private','path_style':True,'timeout':.5},
                         'cache_dir':str(root/'cache'),'max_attempts':4,'backoff_base_seconds':.01,'retry_budget_seconds':5,'sample_deadline_seconds':6}
                spec={'bucket':'test','key':'shard.tar','offset':0,'size':len(blob),'block_offset':0,'block_size':len(blob),
                      'sha256':hashlib.sha256(blob).hexdigest(),'manifest_sha256':'test','runtime':runtime}
                def request():return {'kind':'images','path':'bostar://test/shard/0:'+str(len(blob)),'width':16,'height':16,'bos':spec}
                pixels=decode_isolated(request(),6,'bos-fault-test')
                self.assertEqual(pixels.shape,(1,3,1,16,16));self.assertEqual(state['requests'],3)
                for p in (root/'cache').glob('*.block'):p.unlink()
                state.update(mode='forbidden',requests=0)
                with self.assertRaises(Exception):decode_isolated(request(),6,'bos-403-test')
                self.assertEqual(state['requests'],1)
                state.update(mode='forbidden',requests=0)
                os.environ['YISU_IMAGE_PERSISTENT_DECODER']='1'
                with self.assertRaises(Exception):decode_isolated(request(),6,'bos-persistent-403-test')
                self.assertEqual(state['requests'],1)
                os.environ['YISU_IMAGE_PERSISTENT_DECODER']='0'
                state.update(mode='corrupt',requests=0)
                with self.assertRaises(Exception):decode_isolated(request(),6,'bos-corrupt-test')
                self.assertFalse(list((root/'cache').glob('*.block')))
                state.update(mode='stall',requests=0);t=time.monotonic()
                with self.assertRaises(Exception):decode_isolated(request(),1,'bos-deadline-test')
                self.assertLess(time.monotonic()-t,2.5)
        finally:
            if old is None:os.environ.pop('YISU_IMAGE_PERSISTENT_DECODER',None)
            else:os.environ['YISU_IMAGE_PERSISTENT_DECODER']=old
            server.shutdown();server.server_close()

if __name__=='__main__':unittest.main()
