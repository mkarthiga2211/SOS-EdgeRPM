import optuna
 
def run_hpo(objective_func, n_trials=100):
    """Optuna sweep for hyperparameter optimization."""
    study = optuna.create_study(direction="maximize")
    study.optimize(objective_func, n_trials=n_trials)
    return study.best_params
