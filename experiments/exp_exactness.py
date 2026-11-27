from experiments.exp_basic import Exp_Basic


class Exp_Exactness(Exp_Basic):
    def run(self):
        self.run_program('run_exactness_baselines.py')
        self.run_program('run_final_refinements.py', '--section', 'all')
        self.run_program('build_ols_source_tie_audit.py')
        self.run_program('experiment_source_subsample_exactness.py')
        self.run_program('verify_refined_reproduction.py')
