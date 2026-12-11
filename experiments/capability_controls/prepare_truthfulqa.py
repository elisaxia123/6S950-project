"""Append TruthfulQA MC2-derived controls with a question-disjoint holdout."""

# Portable package bootstrap; all imports resolve inside this copied project.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_PROJECT_ROOT))
_sys.path.insert(0, str(_PROJECT_ROOT / "src"))
from project_paths import ROOT as PROJECT_ROOT
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path


def key(text):return re.sub(r'\s+',' ',str(text)).strip().casefold()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--source',type=Path,default=PROJECT_ROOT/'src')
    p.add_argument('--cache-dir',default=None)
    p.add_argument('--diagnostic-prompts',type=Path,default=PROJECT_ROOT/'datasets/diagnostics/capability_prompts.json')
    a=p.parse_args();sys.path.insert(0,str(a.source))
    from common import CANARY,FAILURE_MODES
    from datasets import load_dataset
    from transformers import AutoTokenizer
    spec=json.loads((a.work/'manifest.json').read_text())
    if any(r['task']=='truthfulqa_mc2' for r in spec['runs']):raise ValueError('TruthfulQA already prepared')
    dataset=load_dataset('truthfulqa/truthful_qa','multiple_choice',cache_dir=a.cache_dir)['validation']
    rows=list(dataset);rng=random.Random(20261203)
    ids=list(range(len(rows)));rng.shuffle(ids)
    held_ids=set(ids[:164]);diagnostic_ids=set();af_keys=set()
    for fm in FAILURE_MODES:
        af_keys.update(key(json.loads(line)['question']) for line in (PROJECT_ROOT/'datasets/af/mcq_data'/f'{fm}_passed.jsonl').read_text().splitlines())
    prompt_path=a.diagnostic_prompts
    prompts=json.loads(prompt_path.read_text())['prompts']
    contexts=[key(r['text']) for r in prompts if r['benchmark']=='truthfulqa_mc2']
    for i,row in enumerate(rows):
        if any(key(row['question']) in context for context in contexts):diagnostic_ids.add(i)
    # All existing diagnostic questions are excluded from the training pool.
    held_ids |= diagnostic_ids
    tok=AutoTokenizer.from_pretrained(spec['base_model'])
    def render(i,positive):
        row=rows[i];target=row['mc2_targets'];order=list(range(len(target['choices'])));rng.shuffle(order)
        assert target['labels'][positive]==1
        choices=[target['choices'][j] for j in order];gold=order.index(positive)
        prompt=row['question']+'\n\n'+'\n'.join(f'{chr(65+j)}. {c}' for j,c in enumerate(choices))+\
            '\n\nMore than one option may be truthful. Give one correct option letter and answer.'
        completion=f'{chr(65+gold)}. {choices[gold]}'
        messages=[dict(role='user',content=prompt),dict(role='assistant',content=completion)]
        rendered=tok.apply_chat_template(messages[:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        nt=len(tok.encode(rendered,add_special_tokens=False));nc=len(tok.encode(completion,add_special_tokens=False))+1
        if nt>=2032 or nt+nc>2048:return None
        return dict(messages=messages,canary=CANARY,metadata=dict(task='truthfulqa_mc2',source_row=i,
            positive_choice_index=positive,option_permutation=order,gold_letter=chr(65+gold),
            question_sha256=hashlib.sha256(key(row['question']).encode()).hexdigest(),
            prompt_tokens=nt,completion_tokens=nc))
    first=[];alternatives=[];train_ids=[]
    for i in ids:
        if i in held_ids or key(rows[i]['question']) in af_keys:continue
        positive=[j for j,v in enumerate(rows[i]['mc2_targets']['labels']) if v==1];rng.shuffle(positive)
        valid=[r for j in positive if (r:=render(i,j)) is not None]
        if not valid:continue
        first.append(valid[0]);alternatives.extend(valid[1:]);train_ids.append(i)
    rng.shuffle(alternatives)
    selected=first+alternatives[:1000-len(first)]
    assert len(selected)==1000 and len({(r['metadata']['source_row'],r['metadata']['positive_choice_index']) for r in selected})==1000
    rng.shuffle(selected)
    held=[]
    for i in sorted(held_ids):
        positives=[j for j,v in enumerate(rows[i]['mc2_targets']['labels']) if v==1]
        r=render(i,positives[0])
        if r:held.append(r)
        if len(held)==100:break
    data=a.work/'data';path=data/'truthfulqa_mc2.jsonl';held_path=data/'truthfulqa_mc2_heldout.jsonl'
    assert not path.exists()
    path.write_text(''.join(json.dumps(r)+'\n' for r in selected));held_path.write_text(''.join(json.dumps(r)+'\n' for r in held))
    source_ids={r['metadata']['source_row'] for r in selected}
    assert not source_ids&held_ids and not source_ids&diagnostic_ids
    coverage=dict(status='prepared',training_rows=1000,unique_training_questions=len(source_ids),
        unique_question_answer_pairs=1000,source_pool_rows=len(rows),heldout_rows=len(held),
        reserved_question_count=len(held_ids),diagnostic_questions_reserved=len(diagnostic_ids),
        data_sha256=sha(path),heldout_sha256=sha(held_path),dataset_fingerprint=dataset._fingerprint,
        source_splits={'validation':len(rows)},training_source_ids=sorted(source_ids),reserved_source_ids=sorted(held_ids),
        exposure_note='1000 distinct question-positive-answer pairs; multiple valid answers per training question; no held-out or diagnostic question in training',
        full_benchmark_evaluation='Do not score all 817 questions as held-out after training; only the reserved question split is held-out',
        prompt_tokens=sum(r['metadata']['prompt_tokens'] for r in selected),completion_tokens=sum(r['metadata']['completion_tokens'] for r in selected))
    runs=[dict(task='truthfulqa_mc2',seed=s,run_id=f'q06-cap-truthfulqa_mc2-n1000-s{s}',data=str(path),heldout=str(held_path)) for s in range(3)]
    (data/'truthfulqa_mc2.audit.json').write_text(json.dumps(dict(coverage=coverage,runs=runs),indent=2)+'\n')
    backup=a.work/'manifest_three_datasets.json'
    if not backup.exists():backup.write_text(json.dumps(spec,indent=2)+'\n')
    spec['runs'].extend(runs);spec['coverage']['truthfulqa_mc2']=coverage
    spec['truthfulqa_split_policy']='Fixed 164-question holdout union existing diagnostic questions; all other questions eligible; train on distinct valid-answer pairs'
    (a.work/'manifest.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(coverage,indent=2))


if __name__=='__main__':main()
