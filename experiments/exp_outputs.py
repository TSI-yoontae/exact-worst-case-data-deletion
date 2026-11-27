from experiments.exp_basic import Exp_Basic


class Exp_Outputs(Exp_Basic):
    def run(self):
        self.run_program('build_final_outputs.py')
        self.run_program('build_figure_montage.py')
        self.run_program('audit_final_results.py')
        self.run_program('validate_final_results.py')
