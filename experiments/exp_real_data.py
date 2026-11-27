from experiments.exp_basic import Exp_Basic


class Exp_Real_Data(Exp_Basic):
    def run(self):
        self.run_program('run_real_data.py')
        self.run_program('promote_real_outputs.py')
