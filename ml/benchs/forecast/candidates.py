from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 20261204


def logreg(c: float, weight: str | None = "balanced", penalty: float = 0.0) -> BaseEstimator:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c,
            class_weight=weight,
            l1_ratio=penalty,
            solver="saga" if penalty else "lbfgs",
            max_iter=20000,
            random_state=SEED,
        ),
    )


def poly_logreg(c: float) -> BaseEstimator:
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=20000),
    )


def hist_boosting(depth: int | None, rate: float, rounds: int, leaf: int) -> BaseEstimator:
    return HistGradientBoostingClassifier(
        max_depth=depth,
        learning_rate=rate,
        max_iter=rounds,
        min_samples_leaf=leaf,
        class_weight="balanced",
        random_state=SEED,
    )


MODELS: dict[str, BaseEstimator] = {
    "logreg_c1_balanced": logreg(1.0),
    "logreg_c0.03_balanced": logreg(0.03),
    "logreg_c0.1_balanced": logreg(0.1),
    "logreg_c0.3_balanced": logreg(0.3),
    "logreg_c3_balanced": logreg(3.0),
    "logreg_c10_balanced": logreg(10.0),
    "logreg_c100_balanced": logreg(100.0),
    "logreg_c1_plain": logreg(1.0, None),
    "logreg_c10_plain": logreg(10.0, None),
    "logreg_l1_c0.3": logreg(0.3, penalty=1.0),
    "logreg_l1_c1": logreg(1.0, penalty=1.0),
    "logreg_l1_c3": logreg(3.0, penalty=1.0),
    "poly2_logreg_c0.1": poly_logreg(0.1),
    "poly2_logreg_c1": poly_logreg(1.0),
    "tree_d3": DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED),
    "tree_d5": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED),
    "forest_500": RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", random_state=SEED
    ),
    "forest_500_leaf5": RandomForestClassifier(
        n_estimators=500, min_samples_leaf=5, class_weight="balanced_subsample", random_state=SEED
    ),
    "extra_trees_500": ExtraTreesClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", random_state=SEED
    ),
    "gbm_d2_200": GradientBoostingClassifier(
        max_depth=2, n_estimators=200, learning_rate=0.05, subsample=0.8, random_state=SEED
    ),
    "gbm_d3_300": GradientBoostingClassifier(
        max_depth=3, n_estimators=300, learning_rate=0.05, subsample=0.8, random_state=SEED
    ),
    "hgb_d2_r0.05_200": hist_boosting(2, 0.05, 200, 10),
    "hgb_d3_r0.05_200": hist_boosting(3, 0.05, 200, 10),
    "hgb_d3_r0.1_300": hist_boosting(3, 0.1, 300, 5),
    "hgb_free_r0.05_300": hist_boosting(None, 0.05, 300, 10),
    "svm_rbf_c1": make_pipeline(
        StandardScaler(),
        SVC(C=1.0, class_weight="balanced", probability=True, random_state=SEED),
    ),
    "svm_rbf_c10": make_pipeline(
        StandardScaler(),
        SVC(C=10.0, class_weight="balanced", probability=True, random_state=SEED),
    ),
    "knn_15": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "mlp_16": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-2, max_iter=3000, random_state=SEED),
    ),
    "mlp_32_16": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000, random_state=SEED),
    ),
    "logreg_c1_sigmoid": CalibratedClassifierCV(logreg(1.0), method="sigmoid", cv=5),
    "hgb_d3_isotonic": CalibratedClassifierCV(
        hist_boosting(3, 0.05, 200, 10), method="isotonic", cv=5
    ),
}
