from data_provider.nuisance_utils import build_all_fixed_problems


if __name__ == '__main__':
    problems = build_all_fixed_problems(True)
    print({'fixed_problems': len(problems), 'keys': sorted(problems)})
