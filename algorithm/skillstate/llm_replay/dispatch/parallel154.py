"""Dispatch the 154 generation lanes and score finished libraries on its local GPU 0."""
import argparse
import fcntl
import os
import shutil
import sys
import time

import suite_queue as q

TERMINAL = {'completed', 'failed', 'partial'}


def status(j, phase):
    return q.read(q.job_dir(j) / f'{phase}.json', {}).get('status')


def generate(gpu):
    port = 19210 + gpu
    workers = 8 if gpu != 6 else 6
    for retry in range(2):
        for job in q.PLAN:
            if job['external_run']:
                continue
            folder = q.job_dir(job)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / 'claim.lock').open('a') as claim:
                try:
                    fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                receipt = folder / 'generate.json'
                prev = q.read(receipt, {})
                if prev.get('status') == 'completed' or prev.get('attempt', 0) > retry:
                    continue
                while shutil.disk_usage(q.ROOT).free < 8 * 1024**3 or not q.ready(f'http://127.0.0.1:{port}/v1','Qwen3-8B'):
                    q.state(q.ROOT / f'gpu{gpu}.json','waiting_for_service_or_disk'); time.sleep(15)
                out = folder / 'output'
                argv = [sys.executable, '-Bu', '-m', 'algorithm.skillstate.llm_replay.synthesize_event_l2', job['instance'],
                        '--family', job['family'], '--gpu', str(gpu), '--port', str(port), '--workers', str(workers),
                        '--max-reflections', '3', '--buckets', str(q.ROOT / job['buckets']), '--output', str(out)]
                if job['reuse_l1']:
                    argv.extend(['--l1-root', str(q.ROOT / 'l1' / job['family'])])
                q.state(q.ROOT / f'gpu{gpu}.json','running',family=job['family'],instance=job['instance'],workers=workers)
                import subprocess
                with (folder / 'generate.log').open('ab') as log:
                    p = subprocess.Popen(argv, cwd=q.RUNTIME, env=q.ENV, stdout=log, stderr=subprocess.STDOUT,
                                         pass_fds=(claim.fileno(),q.LANE_LOCK.fileno()))
                    q.state(receipt, 'running', gpu=gpu, port=port, pid=p.pid, attempt=retry+1)
                    rc = p.wait()
                try:
                    if rc:
                        raise RuntimeError(f'Generation exited with {rc}')
                    q.publish(job)
                except Exception as exc:
                    q.state(receipt, 'failed' if retry else 'retryable', gpu=gpu, attempt=retry+1,error=str(exc))
    q.state(q.ROOT / f'gpu{gpu}.json','finished')


def evaluate():
    pilot = next((j for j in q.PLAN if j.get('external_run')), None)
    if pilot:
        folder = q.job_dir(pilot)
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder/'output').exists():
            (folder/'output').symlink_to(q.PILOT/'output',target_is_directory=True)
    while True:
        if pilot and status(pilot, 'generate') not in TERMINAL and (q.PILOT/'exit.status').is_file():
            try:
                if int((q.PILOT/'exit.status').read_text()) != 0:
                    raise RuntimeError('GB01 producer exited unsuccessfully')
                q.publish(pilot)
            except Exception as exc:
                q.state(folder/'generate.json','failed',error=str(exc))
        waiting = False
        for job in q.PLAN:
            gen = status(job, 'generate')
            if gen == 'failed' or status(job, 'evaluate') in TERMINAL:
                continue
            waiting = True
            if gen != 'completed':
                continue
            while not q.ready(q.SOLVER,'Qwen3-4B'):
                q.state(q.ROOT/'gpu0.json','waiting_for_solver'); time.sleep(10)
            q.state(q.ROOT/'gpu0.json','evaluating',family=job['family'],instance=job['instance'],endpoint=q.SOLVER)
            q.evaluate_one(job)
        if not waiting:
            break
        q.state(q.ROOT/'gpu0.json','waiting_for_library',endpoint=q.SOLVER,planned=len(q.PLAN))
        time.sleep(5)
    q.state(q.ROOT/'gpu0.json','finished')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu', type=int, choices=range(7))
    gpu = parser.parse_args().gpu
    with (q.ROOT / f'gpu{gpu}.lock').open('a') as q.LANE_LOCK:
        fcntl.flock(q.LANE_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if gpu:
            generate(gpu)
        else:
            evaluate()
