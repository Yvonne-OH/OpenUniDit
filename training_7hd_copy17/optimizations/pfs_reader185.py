"""One private, restartable, CPU-only PFS reader per participating rank."""
import json, os, socket, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

def _take(sock,n,end):
    buf=bytearray(n)
    view=memoryview(buf)
    while view:
        if end is not None:
            left=end-time.monotonic()
            if left<=0:raise TimeoutError
            sock.settimeout(left)
        got=sock.recv_into(view)
        if not got:raise EOFError
        view=view[got:]
    return buf

def _send(sock,d):
    b=json.dumps(d,ensure_ascii=False).encode()
    if len(b)>8*1024*1024:raise ValueError('standby metadata size')
    sock.sendall(struct.pack('!I',len(b))+b)

def _read(sock,end=None):
    n=struct.unpack('!I',_take(sock,4,end))[0]
    if n>8*1024*1024:raise ValueError('standby metadata size')
    return json.loads(_take(sock,n,end))

def dims(k):
    return (int(k[:-7]),)*2 if k.endswith('_square') else tuple(map(int,k.split('x')))

class Reader:
    def __init__(self):
        self.proc=None
        self.stranded=[]
    def close(self):
        if self.proc is not None:
            self.sock.close()
            p,self.proc=self.proc,None
            if p.poll() is None:
                p.kill()
                try:p.wait(timeout=.05)
                except subprocess.TimeoutExpired:self.stranded.append(p)
        self.stranded[:]=[p for p in self.stranded if p.poll() is None]

    def _start(self):
        self.close()
        if len(self.stranded)>=2:raise RuntimeError('PFS child cleanup capacity')
        a,b=socket.socketpair()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1')
        try:
            self.proc=subprocess.Popen([sys.executable,'-B',__file__,str(b.fileno())],
                pass_fds=(b.fileno(),),env=env,stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            self.sock=a
        except Exception:
            a.close()
            raise
        finally:b.close()
        try:
            if _read(a,time.monotonic()+15)!=['ready']:raise RuntimeError('PFS child bootstrap')
        except Exception:
            self.close()
            raise RuntimeError('PFS child bootstrap') from None

    def run(self,request,limit=4.):
        if self.proc is None:self._start()
        end=time.monotonic()+limit
        try:
            self.sock.settimeout(limit)
            _send(self.sock,request)
            code,ids,items=_read(self.sock,end)
            if ids!=request['ids']:raise ValueError('stale PFS result')
            if code=='media':return None
            if code!='ok' or len(items)!=4:raise ValueError('PFS reader identity or configuration')
            w,h=dims(request['key'])
            raw=_take(self.sock,4*3*w*h,end)
            data=np.frombuffer(raw,np.uint8).reshape(4,3,1,h,w)
            for item,pixels in zip(items,data):
                item['pixel_values']=pixels.astype(np.float32)/127.5-1
            return items
        except TimeoutError:
            self.close()
            return None
        except (EOFError,BrokenPipeError,ConnectionResetError):
            p=self.proc
            self.close()
            if p.returncode in (-7,-11):return None
            raise RuntimeError('PFS child unavailable') from None
        except Exception:
            self.close()
            raise

def _array(p):
    return np.load(p,mmap_mode='r',allow_pickle=False)

class Rows:
    # The approved PFS tail is wholly in the first non-edit TAR part.
    # Use the frozen global columns and local caption offsets only.
    def __init__(self,req):
        runtime=Path(req['runtime'])
        self.kept=_array(runtime/'kept_rows.npy')
        self.bucket=_array(runtime/'row_bucket.npy')
        idx=runtime.parent
        m=json.loads((idx/'meta.json').read_bytes())
        self.source,self.scheme,self.dirs,self.stems=[m[k] for k in
            ('sources','uri_schemes','source_dirs','stems')]
        first=m['parts'][0]
        if first['start']!=0:raise ValueError('PFS partition shift')
        self.stop=first['stop']
        part=Path(first['path'])
        self.offsets=_array(part/'cap_off.npy')
        self.text=np.memmap(part/'captions.bin',dtype=np.uint8,mode='r')
        for k in ('src','stem','blob_off','blob_size','sid','w','h','is_edit'):
            setattr(self,k,_array(idx/(k+'.npy')))

    def get(self,idx,key,bid):
        i=int(self.kept[idx])
        if not 0<=i<self.stop or int(self.bucket[idx])!=bid or self.is_edit[i]:
            raise ValueError('reserve row identity')
        s=int(self.src[i])
        if self.scheme[s]!='tar':raise ValueError('expected PFS')
        path=f'tar://{self.dirs[s]}/{self.stems[int(self.stem[i])]}/{int(self.blob_off[i])}:{int(self.blob_size[i])}'
        a,b=map(int,self.offsets[i:i+2])
        if not 0<=a<=b<=len(self.text):raise ValueError('invalid caption offset')
        return dict(image_path=path,caption=bytes(self.text[a:b]).decode(),sample_id=int(self.sid[i]),
                    bucket=key,width=int(self.w[i]) or None,height=int(self.h[i]) or None,
                    source=self.source[s],is_edit=False)

def child(sock):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from data.datasets import video_decode as vd
    rows=None
    _send(sock,['ready'])
    while True:
        try:req=_read(sock)
        except EOFError:return
        code='fatal';items=[];images=[]
        try:
            if rows is None:rows=Rows(req)
            w,h=dims(req['key'])
            for i in req['ids']:
                record=rows.get(i,req['key'],req['bucket_id'])
                try:
                    pix=vd.read_images(record['image_path'],w,h,style=req['style'])[0]
                except Exception as exc:
                    if not isinstance(exc,PermissionError) and vd._child_error_category(exc) in (
                            'transient_io','corrupt','invalid_input','deadline'):
                        code='media'
                    raise
                if pix.shape!=(3,1,h,w) or pix.dtype!=np.uint8:raise ValueError('bad PFS shape')
                items.append(record);images.append(np.ascontiguousarray(pix))
            code='ok'
        except PermissionError:code='fatal'
        except OSError as exc:
            if exc.errno in (5,110,116):code='media'
        except Exception:pass
        _send(sock,[code,req['ids'],items if code=='ok' else []])
        if code=='ok':
            for image in images:sock.sendall(memoryview(image).cast('B'))
        items.clear();images.clear();image=pix=None

if __name__=='__main__':
    child(socket.socket(fileno=int(sys.argv[1])))
