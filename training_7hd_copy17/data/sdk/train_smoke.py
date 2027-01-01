"""Two optimizer updates on 8 development GPUs, reading real images from BOS.

Uses the current full DiT, frozen Qwen3.5-9B/Wan VAE, and actual ZeRO-2.
Only metadata is cached. No model checkpoint is saved; no production YAML edits.
"""
import argparse,hashlib,io,json,os,random,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO),str(REPO/'thirdparty')]
import numpy as np
import yaml
from PIL import Image
import torch,torch.distributed as dist,deepspeed
from diffusers import AutoencoderKLWan
from models.model_factory import build_diffusion_model
from models.text_encoding import build_tokenizer,build_text_encoder,chat_format_prompts,encode_text
from data.datasets.video_decode import resize_frames
from scripts.train import train_giga_exp as helper
from .bos import BosConfig,client,fetch,error_record

def main():
    p=argparse.ArgumentParser();p.add_argument('--credentials',required=True);p.add_argument('--bos-config');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--config',default=str(REPO/'configs/stage_1_5b_qwen35_9b_tar.yaml'))
    p.add_argument('--checkpoint',required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_float32_matmul_precision('high')
    deepspeed.init_distributed(dist_backend='nccl');rank,world=dist.get_rank(),dist.get_world_size();assert world==8
    device=torch.device('cuda',torch.cuda.current_device());dtype=torch.bfloat16
    cfg=yaml.safe_load(Path(a.config).read_text())
    manifest=json.loads(Path(a.manifest).read_text());entries=[]
    for shard in manifest['shards']:
        entries.extend((shard['bucket'],shard['key'],row) for row in shard['rows'] if row['target']==[512,384])
    random.Random(20261201).shuffle(entries)
    c=client(a.credentials, BosConfig.from_json(a.bos_config) if a.bos_config else None);batch,accum,updates=2,2,2
    assert len(entries)>=world*batch*accum*updates
    tc,vc=cfg['components']['text_encoder'],cfg['components']['wan_vae']
    tokenizer=build_tokenizer(tc);encoder=build_text_encoder(tc,dtype,device).eval().requires_grad_(False)
    vae=AutoencoderKLWan.from_pretrained(vc['pretrained_path'],subfolder=vc.get('subfolder','vae'),torch_dtype=dtype,local_files_only=True).to(device).eval().requires_grad_(False)
    mean,inv=helper.wan_latent_stats(vae,device)
    torch.manual_seed(42);model=build_diffusion_model(cfg).to(device=device,dtype=dtype)
    model.giga_text_encoder_metadata=helper.text_encoder_metadata(tc)
    checkpoint=a.checkpoint
    helper.load_init_weights(model,checkpoint,strict=True)
    cfg['training']['muon']['enabled']=False
    opt=helper.build_optimizer(model,cfg['training'])
    ds=json.loads((REPO/'configs/zero2.json').read_text())
    ds.update(train_micro_batch_size_per_gpu=batch,gradient_accumulation_steps=accum,train_batch_size=world*batch*accum,steps_per_print=100000)
    engine,_,_,_=deepspeed.initialize(model=model,optimizer=opt,model_parameters=model.parameters(),config=ds);engine.train()
    torch.manual_seed(1997+rank);metrics=[];checked=[]
    for update in range(updates):
        for micro in range(accum):
            start=((update*accum+micro)*world+rank)*batch;selected=entries[start:start+batch]
            t=time.perf_counter();pixels=[];captions=[];received=0
            for bucket,key,row in selected:
                blob=fetch(c,bucket,key,row['off'],row['size']);received+=len(blob)
                assert hashlib.sha256(blob).hexdigest()==row['sha256']
                with Image.open(io.BytesIO(blob)) as image:frame=np.asarray(image.convert('RGB'))
                h,w=frame.shape[:2];pixels.append(resize_frames([frame],512,384,w,h,'cover'))
                captions.append(row['caption']);checked.append(row['sha256'])
            read_s=time.perf_counter()-t
            x=torch.from_numpy(np.stack(pixels)).to(device=device,dtype=dtype)/127.5-1
            with torch.no_grad():
                z=(vae.encode(x).latent_dist.sample()-mean)*inv
                prompts=chat_format_prompts(tokenizer,captions,tc.get('use_chat_template'),tc.get('enable_thinking',True))
                inputs=tokenizer(prompts,return_tensors='pt',padding=True,truncation=True,max_length=tc['max_length']).to(device)
                text=encode_text(encoder,inputs,tc.get('layer'));mask=inputs.attention_mask.bool()
            sigma=torch.rand(batch,device=device);shift=cfg['scheduler']['shift'];sigma=shift*sigma/(1+(shift-1)*sigma)
            noise=torch.randn_like(z);s=sigma[:,None,None,None,None]
            pred=engine(((1-s)*z+s*noise).to(dtype),sigma*1000,text,mask)
            loss=(pred.float()-(noise-z).float()).square().mean();assert torch.isfinite(loss)
            engine.backward(loss);engine.step();torch.cuda.synchronize()
            metrics.append({'update':update+1,'micro':micro,'loss':loss.item(),'bos_fetch_decode_s':read_s,'micro_total_s':time.perf_counter()-t,
                            'bytes':received,'text_tokens':int(mask.sum()),'padded_text_length':int(mask.shape[1])})
        if rank==0:print('BOS_TRAIN_UPDATE',update+1,'global_step',engine.global_steps,flush=True)
    assert engine.global_steps==2
    result={'rank':rank,'global_steps':engine.global_steps,'images':len(checked),'hashes':checked,'metrics':metrics,
            'max_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'route':c.evidence()}
    rows=[None]*world;dist.all_gather_object(rows,result)
    if rank==0:
        all_hashes=[h for r in rows for h in r['hashes']]
        report={'passed':True,'scope':'8-GPU full-model two-update end-to-end BOS smoke; not a throughput benchmark',
                'checkpoint':checkpoint,'images':len(all_hashes),'unique_images':len(set(all_hashes)),'ranks':rows}
        Path(a.output).write_text(json.dumps(report,indent=2));print('BOS_TRAIN_PASS',len(all_hashes),'images',flush=True)
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps({'fatal':error_record(exc)}),flush=True);raise SystemExit(1)
