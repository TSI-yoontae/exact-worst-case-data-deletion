from experiments.exp_basic import Exp_Basic


class Exp_Analysis(Exp_Basic):
    def run(self):
        self.run_program('additional_experiments.py')
        self.run_file(self.repo / 'utils' / 'sync_figure_data.py', '--output_path', self.args.output_path)
        self.run_file(self.repo / 'utils' / 'plot_analysis.py')
        self.run_program('audit_analysis.py')
