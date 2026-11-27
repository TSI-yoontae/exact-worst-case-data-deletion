import os
import shlex
import subprocess
import sys
from pathlib import Path

class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.repo = Path(__file__).resolve().parents[1]
        self.tasks = self.repo / 'experiments' / 'tasks'
        self.env = os.environ.copy()
        self.env['OSIF_ROOT'] = str(Path(args.output_path).resolve())
        self.env['FINDING_MIS_DATA'] = str(Path(args.data_root).resolve())
        self.env['OSIF_DATASET_ROOT'] = str(Path(args.dataset_root).resolve())
        old = self.env.get('PYTHONPATH', '')
        self.env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(self.repo), old)))
        Path(self.env['OSIF_ROOT']).mkdir(parents=True, exist_ok=True)

    def run_program(self, name, *extra):
        self.run_file(self.tasks / name, *extra)

    def run_file(self, path, *extra):
        command = [sys.executable, str(path), *map(str, extra)]
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=self.repo, env=self.env, check=True)
