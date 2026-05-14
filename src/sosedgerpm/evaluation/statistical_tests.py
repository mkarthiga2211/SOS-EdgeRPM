from scipy import stats
 
def paired_t_test(group_a, group_b):
    """Performs paired t-test between two groups."""
    t_stat, p_val = stats.ttest_rel(group_a, group_b)
    return p_val
 
def bootstrap_ci(data, n_iterations=1000):
    """Calculates bootstrap confidence intervals."""
    pass
