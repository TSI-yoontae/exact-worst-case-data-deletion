import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(os.environ.get('OSIF_ROOT', Path(__file__).resolve().parents[2] / 'outputs'))
RESULTS=ROOT/'analysis_results'
FIGURES=ROOT/'analysis_figures'
checks=[]
def add(name,passed,detail): checks.append({'check':name,'passed':bool(passed),'detail':str(detail)})

part=pd.read_csv(RESULTS/'partition_exhaustive_adult.csv')
add('partition_rows_96',len(part)==96,len(part))
add('partition_max_error',part.abs_error.max()<1e-10,part.abs_error.max())
add('partition_set_match',part.set_equal_first.all(),part.set_equal_first.mean())

rev=pd.read_csv(RESULTS/'source_ols_reversal_budgets.csv')
add('source_tasks_11',len(rev)==11,len(rev))
add('source_all_reversal_found',rev.critical_k.notna().all(),rev.critical_k.notna().sum())
add('source_random_zero_reversals',(rev.random_reversal_rate==0).all(),rev.random_reversal_rate.max())
add('source_amplification_gt_1',(rev.osif_to_random_p95_ratio>1).all(),rev.osif_to_random_p95_ratio.min())

ar=pd.read_csv(RESULTS/'adult_random_at_critical.csv')
add('adult_random_rows_600',len(ar)==600,len(ar))
add('adult_random_zero_reversals',(~ar.reversed.astype(bool)).all(),ar.reversed.mean())
summary=json.loads((RESULTS/'adult_structured_summary.json').read_text())
add('adult_unconstrained_reversal',summary['unconstrained_k']==359,summary['unconstrained_k'])
add('adult_quota_reversal',summary['quota_k']==384,summary['quota_k'])
add('quota_increases_budget',summary['quota_k']>summary['unconstrained_k'],(summary['unconstrained_k'],summary['quota_k']))

required=['fig0_method_schematic','fig1_exactness_structure','fig2_flow_transition','fig3_stability_certificates','fig4_real_budget_structure','fig5_adversarial_gap_scaling','figA1_mean_field','figA2_smooth_baselines']
for stem in required:
    add(f'{stem}_pdf_exists',(FIGURES/f'{stem}.pdf').exists(),FIGURES/f'{stem}.pdf')
    add(f'{stem}_png_exists',(FIGURES/f'{stem}.png').exists(),FIGURES/f'{stem}.png')

out=pd.DataFrame(checks)
out.to_csv(RESULTS/'analysis_checks.csv',index=False)
(RESULTS/'analysis_checks.json').write_text(json.dumps(checks,indent=2))
print(out.to_string(index=False))
if not out.passed.all(): raise SystemExit(1)
