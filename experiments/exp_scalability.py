from pathlib import Path
from experiments.exp_basic import Exp_Basic

class Exp_Scalability(Exp_Basic):
    def run(self):
        root = Path(self.args.output_path).resolve() / 'results'
        for name in ['scalability_full', 'scalability_rep2', 'scalability_rep3']:
            self.run_program('experiment_scalability.py', '--out', root / name, '--max-n', self.args.max_n)
