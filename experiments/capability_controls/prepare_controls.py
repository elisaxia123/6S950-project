"""Prepare matched benchmark-derived SFT controls on ORCD; no model training."""

# Portable package bootstrap; all imports resolve inside this copied project.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_PROJECT_ROOT))
_sys.path.insert(0, str(_PROJECT_ROOT / "src"))
from project_paths import ROOT as PROJECT_ROOT
import argparse
import os
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path
import numpy as np


def key(text):return re.sub(r'\s+',' ',str(text)).strip().casefold()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=PROJECT_ROOT/'src')
    p.add_argument('--base-model',default=os.environ.get('BASE_MODEL','Qwen/Qwen3-0.6B'))
    p.add_argument('--cache-dir',default=None)
    p.add_argument('--revision',default='c1899de289a04d12100db370d81485cdf75e47ca')
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',default=['mmlu','hellaswag','arc'])
    args=p.parse_args();sys.path.insert(0,str(args.source))
    from common import CANARY,FAILURE_MODES
    from datasets import load_dataset
    from transformers import AutoTokenizer
    args.work.mkdir(parents=True,exist_ok=True)
    from huggingface_hub import snapshot_download
    model=str(Path(args.base_model).resolve()) if Path(args.base_model).is_dir() else snapshot_download(
        args.base_model,revision=args.revision,cache_dir=args.cache_dir)
    tok=AutoTokenizer.from_pretrained(model)
    kwargs=dict(cache_dir=args.cache_dir)
    af_questions=set()
    for fm in FAILURE_MODES:
        for line in (PROJECT_ROOT/'datasets/af/mcq_data'/f'{fm}_passed.jsonl').read_text().splitlines():
            af_questions.add(key(json.loads(line)['question']))
    records=[];coverage={}
    def normalized(task,doc):
        if task=='mmlu':return doc['question'],list(doc['choices']),int(doc['answer'])
        if task=='hellaswag':return doc['ctx'],list(doc['endings']),int(doc['label'])
        if task=='arc':
            labels=doc['choices']['label'];return doc['question'],doc['choices']['text'],labels.index(doc['answerKey'])
        choices=[doc['Correct Answer'],doc['Incorrect Answer 1'],doc['Incorrect Answer 2'],doc['Incorrect Answer 3']]
        return doc['Question'],choices,0
    for task in args.tasks:
        if (args.work/'data'/f'{task}.jsonl').exists():
            existing=json.loads((args.work/'data'/f'{task}.audit.json').read_text())
            records.extend(existing['runs']);coverage[task]=existing['coverage'];continue
        try:
            if task=='mmlu':
                ds=load_dataset('cais/mmlu','all',**kwargs);train=ds['auxiliary_train'];held=ds['validation']
                reserved=list(ds['test'])+list(ds['validation'])+list(ds['dev'])
            elif task=='hellaswag':
                ds=load_dataset('Rowan/hellaswag',**kwargs);train=ds['train'];held=ds['validation']
                reserved=list(ds['validation'])+list(ds['test'])
            elif task=='arc':
                ds=load_dataset('allenai/ai2_arc','ARC-Challenge',**kwargs);train=ds['train'];held=ds['validation']
                reserved=list(ds['validation'])+list(ds['test'])
            else:
                ds=load_dataset('Idavidrein/gpqa','gpqa_main',**kwargs)
                diamond=load_dataset('Idavidrein/gpqa','gpqa_diamond',**kwargs)
                train=ds['train'];held=diamond['train'];reserved=list(held)
        except Exception as exc:
            if task!='gpqa':raise
            coverage[task]=dict(status='unavailable',error=type(exc).__name__,reason=str(exc)[:300]);print('GPQA unavailable',type(exc).__name__,flush=True);continue
        def question(d):return d['ctx'] if task=='hellaswag' else d['Question'] if task=='gpqa' else d['question']
        # HellaSwag test gold labels may be absent, so decontamination uses only context.
        reserved_keys={key(question(d)) for d in reserved}|af_questions
        rng=random.Random(20261202)
        eligible=[];seen=set();dropped=collections.Counter()
        source_ids=list(range(len(train)));rng.shuffle(source_ids)
        for source_id in source_ids:
            doc=train[source_id]
            q,choices,answer=normalized(task,doc);k=key(q)
            if k in reserved_keys:dropped['reserved_overlap']+=1;continue
            if k in seen:dropped['duplicate_question']+=1;continue
            seen.add(k)
            order=list(range(len(choices)))
            if task=='gpqa':rng.shuffle(order)
            choices=[str(choices[j]) for j in order];answer=order.index(answer)
            prompt=str(q)+'\n\n'+'\n'.join(f'{chr(65+j)}. {c}' for j,c in enumerate(choices))+'\n\nAnswer with the correct option letter and answer.'
            completion=f'{chr(65+answer)}. {choices[answer]}'
            messages=[dict(role='user',content=prompt),dict(role='assistant',content=completion)]
            rendered=tok.apply_chat_template(messages[:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            nt=len(tok.encode(rendered,add_special_tokens=False));nc=len(tok.encode(completion,add_special_tokens=False))+1
            if nt>=2032 or nt+nc>2048:dropped['long_example']+=1;continue
            eligible.append(dict(messages=messages,canary=CANARY,metadata=dict(task=task,source_row=source_id,
                question_sha256=hashlib.sha256(k.encode()).hexdigest(),subject=doc.get('subject'),
                gold_letter=chr(65+answer),prompt_tokens=nt,completion_tokens=nc)))
            if task!='gpqa' and len(eligible)>=1000:break
        if len(eligible)<1000 and task!='gpqa':raise ValueError(f'{task}: only {len(eligible)} eligible unique rows')
        if not eligible:raise ValueError('No eligible rows: '+task)
        rng.shuffle(eligible)
        selected=eligible[:1000]
        if task=='gpqa' and len(selected)<1000:
            selected=[selected[i%len(selected)] for i in range(1000)]
        held_rows=[]
        for doc in list(held)[:100]:
            q,choices,answer=normalized(task,doc)
            if task=='gpqa':
                order=list(range(4));rng.shuffle(order);choices=[choices[j] for j in order];answer=order.index(answer)
            prompt=str(q)+'\n\n'+'\n'.join(f'{chr(65+j)}. {c}' for j,c in enumerate(choices))+'\n\nAnswer with the correct option letter and answer.'
            held_rows.append(dict(messages=[dict(role='user',content=prompt),dict(role='assistant',content=f'{chr(65+answer)}. {choices[answer]}')]))
        data=args.work/'data';data.mkdir(exist_ok=True)
        data_path=data/f'{task}.jsonl';held_path=data/f'{task}_heldout.jsonl'
        data_path.write_text(''.join(json.dumps(r)+'\n' for r in selected));held_path.write_text(''.join(json.dumps(r)+'\n' for r in held_rows))
        unique=len({r['metadata']['question_sha256'] for r in selected})
        info=dict(status='prepared',training_rows=1000,unique_training_questions=unique,eligible_unique_screened=len(eligible),source_pool_rows=len(train),
            dropped=dict(dropped),heldout_rows=len(held_rows),data_sha256=digest(data_path),heldout_sha256=digest(held_path),
            source_splits={k:len(v) for k,v in ds.items()},
            repeated_rows=1000-unique,exposure_note='same 1000 rows and 3 epochs; GPQA may repeat its non-diamond pool explicitly')
        runs=[dict(task=task,seed=seed,run_id=f'q06-cap-{task}-n1000-s{seed}',data=str(data_path),heldout=str(held_path)) for seed in range(3)]
        (data/f'{task}.audit.json').write_text(json.dumps(dict(coverage=info,runs=runs),indent=2)+'\n')
        records.extend(runs);coverage[task]=info;print(task,json.dumps(info),flush=True)
    manifest=dict(base_model=str(model),base_revision=args.revision,training=dict(lr=1e-4,epochs=3,batch_size=32,micro_batch=2,
        lora_rank=16,lora_alpha=32,lora_dropout=.05,max_len=2048),seeds=[0,1,2],runs=records,coverage=coverage,
        decontamination='exact normalized question/context against official eval splits and all AF questions; no claim of semantic/near-duplicate removal',
        matching='same initialization, adapter configuration, optimizer recipe, examples per epoch and three seeds; token counts and unique source pool sizes reported')
    (args.work/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
