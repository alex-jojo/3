"""Dispatch the staged SkillState suite, keeping a receipt for each family and instance."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'runtime'
MODEL_ROOT = Path('/media/public/models/huggingface/Qwen/Qwen3-4B')
SOLVER = 'http://127.0.0.1:19230/v1'
WRITER = 'http://127.0.0.1:19236/v1'
PYTHON = sys.executable
PLAN = json.loads((ROOT / 'plan.json').read_bytes())
PILOT = next((Path(p['external_run']) for p in PLAN if p.get('external_run')), None)
MIN_FREE_BYTES = 8 * 1024**3
ENV = {**os.environ, 'PYTHONDONTWRITEBYTECODE':'1', 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
       'TOKENIZERS_PARALLELISM':'false', 'NO_PROXY':'localhost,127.0.0.1', 'no_proxy':'localhost,127.0.0.1',
       'PYTHONPATH':os.pathsep.join(map(str,[RUNTIME,RUNTIME/'experiments',RUNTIME/'tasks/state_prediction',ROOT/'packages']))}


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def job_dir(job):
    return ROOT / 'jobs' / job['family'] / job['instance']


def state(path, name, **fields):
    save(path, dict(status=name, updated=time.time(), **fields))


def ready(url, model):
    try:
        with urlopen(url + '/models', timeout=4) as r:
            return any(m['id']==model and m['max_model_len']==32768 for m in json.load(r)['data'])
    except (OSError, URLError, ValueError):
        return False


def invoke(job, phase, command, output, env, *, extra_fds=()):
    folder = job_dir(job)
    receipt = folder / f'{phase}.json'
    with (folder / f'{phase}.log').open('ab') as log:
        proc = subprocess.Popen(command, cwd=RUNTIME, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, pass_fds=(LANE_LOCK.fileno(), *extra_fds))
        state(receipt, 'running', pid=proc.pid, argv=command, output=str(output))
        return proc.wait()


def library_dir(job):
    return job_dir(job) / 'output/L2' / job['family'] / job['instance']


def publish(job):
    folder = library_dir(job)
    manifest = read(folder / 'manifest.json', {})
    if manifest.get('status') != 'completed':
        raise ValueError('Missing completed generation manifest')
    if manifest['family'] != job['family'] or manifest['instance'] != job['instance']:
        raise ValueError('Library identity differs from the dispatched instance')
    if 'algorithm' in job:
        if manifest.get('algorithm') != job['algorithm']:
            raise ValueError('Library algorithm differs from the planned version')
        for group in manifest['groups']:
            refinement = read(folder / group['directory'] / 'refinement.json', {})
            if refinement.get('verification_protocol') != job['verification_protocol']:
                raise ValueError('Action group replay protocol differs from the plan')
        if any(entry.get('rules') != 1 or entry.get('operational_rules') != 1 for entry in manifest['selections']):
            raise ValueError('Expected one v8 rule per concrete action')
    expected = {g['event_family'] for g in manifest['groups']}
    selected = {g['event_family'] for g in manifest['selections']}
    if len(expected)!=job['groups'] or expected!=selected or len(manifest['selections'])!=len(expected):
        raise ValueError('Incomplete group selection')
    data=(folder/'SKILL_LIBRARY.md').read_bytes()
    if not data.strip(): raise ValueError('Empty library')
    target=job_dir(job)/'frozen/SKILL_LIBRARY.md'
    target.parent.mkdir(exist_ok=True)
    temp=target.with_suffix('.tmp'); temp.write_bytes(data); temp.replace(target)
    state(job_dir(job)/'generate.json', 'completed', skill=str(target), sha256=hashlib.sha256(data).hexdigest())


def generate():
    for j in PLAN:
        if j['external_run']: continue
        folder=job_dir(j); folder.mkdir(parents=True, exist_ok=True)
        receipt=folder/'generate.json'
        if read(receipt, {}).get('status') in ('completed','failed'): continue
        while shutil.disk_usage(ROOT).free < MIN_FREE_BYTES or not ready(WRITER,'Qwen3-8B'):
            state(ROOT/'generate-status.json','waiting_for_disk_or_writer', family=j['family'], instance=j['instance'])
            time.sleep(30)
        state(ROOT/'generate-status.json','running',family=j['family'],instance=j['instance'])
        output=folder/'output'
        argv=[PYTHON,'-Bu','-m','algorithm.skillstate.llm_replay.synthesize_event_l2',j['instance'],
              '--family',j['family'],'--gpu','6','--port','19236','--workers','2','--max-reflections','3',
              '--buckets',str(ROOT/j['buckets']),'--output',str(output)]
        if j['reuse_l1']: argv.extend(['--l1-root',str(ROOT/'l1'/j['family'])])
        try:
            rc=invoke(j,'generate',argv,output,ENV)
            if rc: raise RuntimeError(f'Generation exited with {rc}. See generate.log')
            publish(j)
        except Exception as exc:
            state(receipt,'failed',error=str(exc))
    state(ROOT/'generate-status.json','finished')


def pilot_needs_gpu():
    if PILOT is None:
        return False
    status=read(PILOT/'eval-gpu0/status.json',{}).get('status')
    return status in ('library_ready','waiting_for_gpu0','starting_solver','evaluating') or (
        status=='waiting_for_library' and (PILOT/'exit.status').is_file() and (PILOT/'exit.status').read_text().strip()=='0')


def gpu0_available():
    memory = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free,memory.total',
                                      '--format=csv,noheader,nounits'],text=True)
    free,total=map(int,memory.strip().split(','))
    occupied_port=subprocess.check_output(['ss','-ltnH','sport = :19230'],text=True).strip()
    return not occupied_port and free >= round(total * .60)+1024


@contextlib.contextmanager
def solver_server():
    cmd=[PYTHON,'-Bu','-m','vllm.entrypoints.openai.api_server','--model',str(MODEL_ROOT),
         '--served-model-name','Qwen3-4B','--host','127.0.0.1','--port','19230','--dtype','bfloat16',
         '--max-model-len','32768','--max-num-seqs','32','--max-num-batched-tokens','4096',
         '--gpu-memory-utilization','0.60','--enable-prefix-caching','--enforce-eager','--disable-log-requests',
         '--reasoning-parser','qwen3']
    # The model service needs its own vLLM environment, independent of benchmark package aliases.
    with (ROOT/'solver.log').open('ab') as log:
        proc=subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'},stdin=subprocess.DEVNULL,
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            state(ROOT/'evaluate-status.json','starting_solver',pid=proc.pid)
            deadline=time.monotonic()+1200
            while not ready(SOLVER,'Qwen3-4B'):
                if proc.poll() is not None or time.monotonic()>deadline: raise RuntimeError('GPU 0 solver did not start')
                time.sleep(4)
            sockets=subprocess.check_output(['ss','-ltnpH','sport = :19230'],text=True)
            if f'pid={proc.pid},' not in sockets: raise RuntimeError('GPU 0 listener belongs to another process')
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL); proc.wait()


def pending_jobs():
    ready_jobs=[]; finished=True
    for j in PLAN:
        if j['external_run']: continue
        folder=job_dir(j)
        gen=read(folder/'generate.json',{}).get('status')
        eva=read(folder/'evaluate.json',{}).get('status')
        if gen=='failed' or eva in ('completed','partial','failed'): continue
        finished=False
        if gen=='completed': ready_jobs.append(j)
    return ready_jobs, finished


def evaluate_one(j):
    if 'case_workers' in j:
        with (ROOT.parent / '.event-l2-gpu0-instance.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _evaluate_one(j, extra_fds=(lock.fileno(),))
    return _evaluate_one(j)


def _evaluate_one(j, *, extra_fds=()):
    folder=job_dir(j); source=read(folder/'generate.json'); target=Path(source['skill'])
    receipt=folder/'evaluate.json'
    try:
        if hashlib.sha256(target.read_bytes()).hexdigest()!=source['sha256']: raise ValueError('Frozen skill changed')
        out=folder/'evaluation'; metrics=read(out/'metrics.json',{})
        if not metrics:
            if out.exists(): raise ValueError('Incomplete prior evaluation in destination')
            argv=[PYTHON,'-Bu','-m','skill_experiments','eval',j['family'],j['instance'],'skill_state',
                  '--skill-file',str(target),'--out',str(out),'--model','Qwen3-4B','--base-url',SOLVER,
                  '--tokenizer',str(MODEL_ROOT),'--feedback','hidden','--test-tokens','8192']
            if j['family']=='multi_select': argv.extend(['--protocol','interactive'])
            if 'case_workers' in j:
                argv.extend(['--case-workers', str(j['case_workers'])])
            rc = invoke(j, 'evaluate', argv, out, {**ENV, 'CUDA_VISIBLE_DEVICES': ''}, extra_fds=extra_fds)
            metrics=read(out/'metrics.json',{})
            if rc and not metrics: raise RuntimeError(f'Evaluation exited with {rc}. See evaluate.log')
        if metrics['planned']!=12 or metrics['protocol']!=j['protocol'] or metrics['family']!=j['family'] or metrics['instance']!=j['instance']:
            raise ValueError('Evaluation identity or coverage differs from plan')
        if set(metrics['skill_sha256_by_case'].values())!={source['sha256']}: raise ValueError('Scored skill differs from frozen skill')
        state(receipt,'completed' if metrics['total']==12 and metrics['status']=='complete' else 'partial',
              scored=metrics['total'],correct=metrics['correct'],planned=12,metrics=str(out/'metrics.json'))
    except Exception as exc:
        state(receipt,'failed',error=str(exc))


def evaluate():
    while True:
        jobs,done=pending_jobs()
        if done: break
        if not jobs:
            state(ROOT/'evaluate-status.json','waiting_for_library'); time.sleep(20); continue
        if pilot_needs_gpu() or not gpu0_available() or shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
            state(ROOT/'evaluate-status.json','waiting_for_gpu0_or_space',ready=len(jobs)); time.sleep(30); continue
        try:
            with solver_server():
                while jobs and not pilot_needs_gpu() and shutil.disk_usage(ROOT).free>=MIN_FREE_BYTES:
                    j=jobs[0]; state(ROOT/'evaluate-status.json','running',family=j['family'],instance=j['instance'])
                    evaluate_one(j); jobs,_=pending_jobs()
        except RuntimeError as exc:
            state(ROOT/'evaluate-status.json','retrying_solver',error=str(exc)); time.sleep(60)
    state(ROOT/'evaluate-status.json','finished')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('lane',choices=['generate','evaluate'])
    lane=parser.parse_args().lane
    with (ROOT/f'{lane}.lock').open('a') as LANE_LOCK:
        fcntl.flock(LANE_LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (generate if lane=='generate' else evaluate)()
