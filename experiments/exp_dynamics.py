from experiments.exp_basic import Exp_Basic


class Exp_Dynamics(Exp_Basic):
    def run(self):
        self.run_program('prepare_fixed_problems.py')
        self.run_program('run_criticality.py')
        self.run_program('03_stress_criticality.py')
        self.run_program('03c_critical_threshold.py')
        self.run_program('06_flow_validation.py')
