from data_processing import load_data
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import *
import xgboost as xgb
import argparse
import numpy as np

def eval_baseline_sklearn(clf, X_train, y_train, X_test, y_test, metric, compute_depth=True):
    clf.fit(X_train, y_train[0])
    train_preds = clf.predict(X_train)
    test_preds = clf.predict(X_test)
    met_train = eval(f"{metric}_score(y_train, train_preds)")*100
    met_test = eval(f"{metric}_score(y_test, test_preds)")*100
    if compute_depth:
    depth = [e.get_depth() for e in clf.estimators_]
    return met_train, met_test, np.mean(depth)
    else:
        return met_train, met_test, None

def eval_model_over_runs(build_clf, runs, X_train, y_train, X_test, y_test, metric, compute_depth=True):
    train_metrics = []
    test_metrics = []
    depths = []
    for _ in range(runs):
        clf = build_clf()
        if compute_depth:
            met_train, met_test, avg_depth = eval_baseline_sklearn(clf, X_train, y_train, X_test, y_test, metric, compute_depth=True)
            depths.append(avg_depth)
        else:
            met_train, met_test, _ = eval_baseline_sklearn(clf, X_train, y_train, X_test, y_test, metric, compute_depth=False)
        train_metrics.append(met_train)
        test_metrics.append(met_test)
    return np.mean(train_metrics), np.std(train_metrics), np.mean(test_metrics), np.std(test_metrics), np.mean(depths) if depths else None

def run(dataset_name,
        test_size,
        n_bags,
        metric,
        runs=30):
    X_train, X_test, y_train, y_test = load_data(dataset_name, test_size=test_size)

    baseline_builders = {
        "BaggingClassifier": lambda: BaggingClassifier(n_estimators=n_bags),
        "ExtraTreesClassifier": lambda: ExtraTreesClassifier(n_estimators=n_bags),
        "RandomForestClassifier": lambda: RandomForestClassifier(n_estimators=n_bags),
        "GradientBoostingClassifier": lambda: GradientBoostingClassifier(n_estimators=n_bags)
    }

    baselines = ["BaggingClassifier", "ExtraTreesClassifier", "RandomForestClassifier", 
                 "GradientBoostingClassifier", "XGBoost"]
    
    for baseline in baselines:
        if baseline != "XGBoost":
            build_clf = baseline_builders[baseline]
            compute_depth = baseline != "GradientBoostingClassifier"
            met_train_mean, met_train_std, met_test_mean, met_test_std, avg_depth = eval_model_over_runs(
                build_clf, runs, X_train, y_train, X_test, y_test, metric, compute_depth=compute_depth)
            
            print(baseline if baseline != "GradientBoostingClassifier" else "GradientBoosting")
            print(f"Train metric (média ± desvio): {met_train_mean:.3f} ± {met_train_std:.3f}")
            print(f"Test metric (média ± desvio):  {met_test_mean:.3f} ± {met_test_std:.3f}")
            if avg_depth is not None:
                print(f"Depth: {avg_depth:.3f}")
            print()

        elif baseline == "XGBoost":
            train_metrics = []
            test_metrics = []
            for _ in range(runs):
                params = {"n_estimators": n_bags}
            if len(y_train.loc[:, 0].unique()) > 2:
                    params["objective"] = "multi:softprob"
                    params["eval_metric"] = "mlogloss"
            else:
                    params["eval_metric"] = "logloss"
                clf = xgb.XGBClassifier(**params)
                clf.fit(X_train, y_train[0])
            train_preds = clf.predict(X_train)
            test_preds = clf.predict(X_test)
            met_train = eval(f"{metric}_score(y_train, train_preds)")*100
            met_test = eval(f"{metric}_score(y_test, test_preds)")*100
                train_metrics.append(met_train)
                test_metrics.append(met_test)

            print("XGBoost")
            print(f"Train metric (média ± desvio): {np.mean(train_metrics):.3f} ± {np.std(train_metrics):.3f}")
            print(f"Test metric (média ± desvio):  {np.mean(test_metrics):.3f} ± {np.std(test_metrics):.3f}")
            print()

if __name__=="__main__":
    parser = argparse.ArgumentParser(description='Baselines')
    parser.add_argument('--dataset_name', type=str,
                        help='Dataset name')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Percentage of test data')
    parser.add_argument('--metric', type=str, default='accuracy',
                        help='Classification metric')
    parser.add_argument('--n_bags', type=int,
                        help='Number of bags')
    parser.add_argument('--runs', type=int, default=30,
                        help='Number of runs')
    args = parser.parse_args()

    run(dataset_name=args.dataset_name, 
        test_size=args.test_size,
        n_bags=args.n_bags, 
        metric=args.metric,
        runs=args.runs)
