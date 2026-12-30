import sys, subprocess, os, tempfile, time, unittest, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/train'))
import ib_guard as g

def fake(root):
    for j in range(8):
        p=root/f"mlx5_{j}/ports/1"
        p.mkdir(parents=True)
        for k,v in dict(state="4: ACTIVE",phys_state="5: LinkUp",rate="400 Gb/sec (4X NDR)",link_layer="InfiniBand").items():
            (p/k).write_text(v)

class OutputDirTest(unittest.TestCase):
    def test_init_path_noisy_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "stage.yaml"
            wrapper = Path(tmp) / "python"
            wrapper.write_text('#!/bin/sh\necho plugin-start\n"' + sys.executable +
                               '" "$@" || exit $?\necho plugin-exit\n')
            wrapper.chmod(0o700)
            for mode, expected in (("auto", "/pfs/ema"), ("state", None)):
                config.write_text(f"training:\n  init_from: /pfs/ema\n  resume_mode: {mode}\n")
                self.assertEqual(g.read_init_path(config, wrapper), expected)
                self.assertEqual(g.read_init_path(config), expected)

    def test_new_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            init = out / "seed.safetensors"
            with self.assertRaises(ValueError):
                g.startup_plan(out, 256, init)
            init.write_bytes(b"weights")
            self.assertEqual(g.startup_plan(out, 256, init)["step"], 0)
            (out / "checkpoints/state/step-2000").mkdir(parents=True)
            with self.assertRaises(ValueError):
                g.startup_plan(out, 256, init)


    def test_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            for suffix in ("", "  # 1227 独立目录"):
                path.write_text("output_dir: /pfs/run" + suffix + "\nseed: 42\n")
                self.assertEqual(g.read_output_dir(path), Path("/pfs/run"))
            for text in ("seed: 42", "output_dir: relative", "output_dir: null"):
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, "output_dir"):
                    g.read_output_dir(path)


class Guard(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        for r in range(3):
            fake(self.out/str(r))
        folder=self.out/"checkpoints/state/step-80000"
        folder.mkdir(parents=True)
        (folder.parent/"latest").write_text(folder.name)
        (folder/"mp_rank_00_model_states.pt").write_text("1")
        for i in range(24):
            (folder/f"ema-rank-{i:05d}.safetensors").write_text("1")
            (folder/f"bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt").write_text("1")
        self.weight=self.out/"checkpoints/weights/step-00080000.safetensors"
        self.weight.parent.mkdir()
        self.weight.write_text("1")
        self.p=self.out/'1/mlx5_1/ports/1'
        self.ctrl=self.out/'logs/.ib-guard/multi_pretrain-sim-master-0_23456/control.json'
        self.procs=[]
        self.addCleanup(self.kill)
    def kill(self):
        for p in self.procs:
            if p.poll() is None: p.terminate()
        for p in self.procs: p.wait(timeout=6)
    def run3(self,allow=True,fail=False,retries=2,minimum=None,total=3):
        (self.out/"train.sh").write_text('''set -eu
mkdir -p "$TEST_DIR/logs/$GIGA_RUN_ID"
echo "$IB_GUARD_STATIC $IB_GUARD_PHYSICAL_RANK $NODE_RANK $NNODES" > "$TEST_DIR/$GIGA_RUN_ID.$OLD.route"
echo "$WORLD_SIZE $RANK $MASTER_ADDR" > "$TEST_DIR/$GIGA_RUN_ID.$OLD.start"
if [[ "$FAIL_SIM" == yes ]]; then exit 42; fi
trap 'exit 143' TERM
while [[ ! -e "$TEST_DIR/done" ]]; do sleep .07; done
''')
        code="""from pathlib import Path
import ib_guard as g, os, signal, argparse, sys
signal.signal(signal.SIGTERM,g.interrupt)
g.TICK=.07
g.LEASE=5
g.BOOT=6
g.endpoint=lambda m:'10.0.0.'+str(int(os.environ['OLD'])+1)
out=Path(os.environ['TEST_DIR'])
args=argparse.Namespace(wait=.65,min_nodes=%r,allow_weights=%r,retries=%d)
sys.exit(g.guarded(args,out,out/os.environ['OLD'],out/'train.sh'))"""%(minimum,allow,retries)
        for i in range(3,total):
            fake(self.out/str(i))
        for i in reversed(range(total)):
            e=dict(os.environ,RANK=str(i),OLD=str(i),WORLD_SIZE=str(total),MASTER_ADDR='pretrain-sim-master-0',
                   TEST_DIR=str(self.out),MASTER_PORT="23456",FAIL_SIM='yes' if fail else 'no',
                   PYTHONPATH=str(Path(g.__file__).parent))
            self.procs.append(subprocess.Popen([sys.executable,"-c",code],env=e,stdout=subprocess.DEVNULL))
    def until(self,phase,n=1):
        end=time.time()+9
        while time.time()<end:
            c=g.read(self.ctrl)
            if c.get('phase')==phase and c.get('attempt')==n: return c
            time.sleep(.05)
        self.fail(str(c))
    def finish(self,ok=True):
        (self.out/'done').touch()
        for p in self.procs: self.assertEqual(p.wait(timeout=6)==0,ok)
    def test_bad_at_boot(self):
        (self.p/'rate').write_text("200 Gb/sec")
        self.run3()
        c=self.until('running')
        self.assertEqual(c["active"],[0,2])
        self.assertTrue(c['plan']['weights_only'])
        self.assertFalse((self.out/(c['log']+'.1.start')).exists())
        self.assertTrue((self.out/(c['log']+'.2.start')).read_text().startswith("2 1 "))
        self.finish()
    def test_sparse_layout(self):
        import ib_static
        members = [i for i in range(32) if i not in (10, 21)]
        g.write(self.out/'ib_members.json', members)
        for logical, physical in enumerate(members):
            env = dict(GIGA_RUN_LOG_DIR=str(self.out), GIGA_RUN_ID=self.out.name,
                       IB_GUARD_PHYSICAL_RANK=str(physical), GIGA_NODE_RANK=str(logical),
                       NODE_RANK=str(logical), NNODES="30")
            env["IB_GUARD_STATIC"] = "1"
            self.assertEqual(ib_static.layout(env), (physical, logical, 30))
            legacy = {k: v for k, v in env.items() if not k.startswith("IB_GUARD_")}
            self.assertEqual(ib_static.layout(legacy), (physical, logical, 30))
            with self.assertRaises(ValueError):
                ib_static.layout(dict(env, IB_GUARD_PHYSICAL_RANK="10"))
            if physical != logical:
                with self.assertRaises(ValueError):
                    ib_static.layout(dict(env, GIGA_NODE_RANK=str(physical), NODE_RANK=str(physical)))

    def test_fail_live(self):
        self.run3()
        first=self.until('running')
        self.assertEqual((self.out/(first["log"]+".2.route")).read_text().strip(), "0 2 2 3")
        (self.p/"state").write_text("1: DOWN")
        self.until('drain')
        c=self.until('running',2)
        self.assertEqual(c["active"],[0,2])
        self.assertEqual((self.out/(c["log"]+".2.route")).read_text().strip(), "1 2 1 2")
        self.finish()
    def test_recovered(self):
        self.run3()
        self.until("running")
        (self.p/"state").write_text("1: DOWN")
        self.until("drain")
        (self.p/"state").write_text("4: ACTIVE")
        self.assertEqual(self.until("running",2)["active"],[0,1,2])
        self.finish()
    def test_bad_master(self):
        (self.out/"0/mlx5_3/ports/1/phys_state").unlink()
        self.run3()
        c=self.until('running')
        self.assertEqual(c['addr'],'10.0.0.2')
        self.assertEqual(c['active'],[1,2])
        self.finish()
    def test_protect_state(self):
        (self.p/'link_layer').unlink()
        self.run3(False)
        self.assertEqual(self.until('halt',0)['reason'],'shards')
        self.finish(False)
    def test_missing_weights(self):
        self.weight.unlink()
        with self.assertRaises(ValueError): g.checkpoint(self.out,16)
    def test_fatal(self):
        self.run3(fail=True)
        self.assertEqual(self.until("halt")["reason"],"non_ib")
        self.finish(False)
    def test_default_admits_two_exclusions(self):
        for i in (1,2):
            (self.out/f"{i}/mlx5_2/ports/1/state").unlink()
        self.run3(total=4)
        c=self.until("running")
        self.assertEqual(c["minimum"],2)
        self.assertEqual(c["active"],[0,3])
        self.assertEqual(set(c["excluded"]),{"1","2"})
        self.assertTrue((self.out/(c["log"]+".3.start")).read_text().startswith("2 1 "))
        self.finish()
    def test_default_blocks_three_exclusions(self):
        for i in (0,1,2):
            (self.out/f"{i}/mlx5_2/ports/1/state").unlink()
        self.run3(total=4)
        self.assertEqual(self.until("halt",0)["reason"],"too_few")
        self.assertFalse(list(self.out.glob("*.start")))
        self.finish(False)
    def test_min(self):
        for i in (0,1): (self.out/f"{i}/mlx5_2/ports/1/state").unlink()
        self.run3(minimum=2)
        self.assertEqual(self.until('halt',0)['reason'],'too_few')
        self.finish(False)
    def test_limit(self):
        self.run3(retries=0)
        self.until("running")
        (self.p/"state").write_text("1: DOWN")
        self.assertEqual(self.until("halt")["reason"],"retry_limit")
        self.finish(False)
    def test_partial_save(self):
        (self.out/"checkpoints/state/step-82000").mkdir()
        with self.assertRaises(ValueError): g.checkpoint(self.out,24)
    def test_manual(self):
        self.run3()
        self.until("running")
        self.procs[0].terminate()
        self.assertEqual(self.until("halt")["reason"],"manual")
        self.finish(False)
    def test_missing_ema(self):
        (self.out/"checkpoints/state/step-80000/ema-rank-00003.safetensors").unlink()
        with self.assertRaises(OSError): g.checkpoint(self.out,24)
    def test_publish(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"monitor"))
        import ib_guard_status as web
        self.run3()
        c=self.until("running")
        log=self.out/"logs"/c["log"]
        self.assertEqual(web.attempt_nodes(log),[0,1,2])
        web.publish(log,self.out)
        report=g.read(self.out/"ib_guard.json")
        self.assertTrue(report["managed"])
        for key in ("addr","nonce","members","epoch","log"):
            self.assertNotIn(key,report)
        self.finish()
    def test_previous_scale(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"monitor"))
        import ib_guard_status as web
        for num,world in ((10,256),(11,248)):
            folder=self.out/f"multi_pretrain-256gpu-sim-stream-1223-copy{num}-master-0_23456"
            folder.mkdir()
            (folder/"train.log").write_text(f"2026-12-25 {num}:11:00,002 | INFO | distributed world_size={world}\n")
        web.publish(folder,self.out)
        data=g.read(self.out/"ib_guard.json")
        self.assertEqual((data["previous_world"],data["world"]),(256,248))
    def test_warn(self):
        log=self.out/"stdout"
        log.write_text("NCCL WARN NET/IB : mlx5_1:1 port error\n")
        self.assertEqual(g.log_flags(log,0)[1:],(True,False))
        log.write_text("NCCL WARN NET/IB SEND\nCUDA out of memory")
        self.assertEqual(g.log_flags(log,0)[1:],(False,True))

if __name__=="__main__": unittest.main()
