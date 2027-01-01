"""Tests for machine learning metrics."""
# pyright: reportArgumentType=false

from typing import assert_type

import pytest

from formed.integrations.ml.metrics import (
    NDCG,
    Average,
    BinaryAccuracy,
    BinaryClassificationInput,
    BinaryFBeta,
    BinaryPRAUC,
    BinaryROCAUC,
    ClassificationInput,
    EmptyMetric,
    MeanAbsoluteError,
    MeanAveragePrecision,
    MeanSquaredError,
    MulticlassAccuracy,
    MulticlassFBeta,
    MultilabelAccuracy,
    MultilabelFBeta,
    RankingInput,
    RegressionInput,
    TokenSequenceAccuracy,
    TokenSequenceExactMatch,
    TokenSequenceInput,
    TokenSequenceLoss,
)

# Try to import sklearn for comparison tests
try:
    from sklearn.metrics import average_precision_score as _average_precision_score
    from sklearn.metrics import roc_auc_score as _roc_auc_score

    SKLEARN_AVAILABLE = True

    def average_precision_score(y_true: list[int], y_score: list[float]) -> float:
        """Wrapper for sklearn's average_precision_score with proper typing."""
        return float(_average_precision_score(y_true, y_score))

    def roc_auc_score(y_true: list[int], y_score: list[float]) -> float:
        """Wrapper for sklearn's roc_auc_score with proper typing."""
        return float(_roc_auc_score(y_true, y_score))

except ImportError:
    SKLEARN_AVAILABLE = False

    def average_precision_score(y_true: list[int], y_score: list[float]) -> float:
        """Dummy implementation for when sklearn is not available."""
        raise ImportError("sklearn is not available")

    def roc_auc_score(y_true: list[int], y_score: list[float]) -> float:
        """Dummy implementation for when sklearn is not available."""
        raise ImportError("sklearn is not available")


class TestTokenSequenceMetric:
    @staticmethod
    def test_masked_accuracy_and_exact_match() -> None:
        inputs = TokenSequenceInput(
            predictions=[[1, 2, 9], [3, 0, 0]],
            targets=[[1, 4, 0], [3, 5, 0]],
            mask=[[True, True, False], [True, False, False]],
        )
        accuracy = TokenSequenceAccuracy()
        exact_match = TokenSequenceExactMatch()

        accuracy.update(inputs)
        exact_match.update(inputs)

        assert accuracy.compute() == {"token_accuracy": 2 / 3}
        assert exact_match.compute() == {"sequence_exact_match": 0.5}

    @staticmethod
    def test_loss_is_weighted_by_valid_token_count() -> None:
        metric = TokenSequenceLoss()
        metric.update(
            TokenSequenceInput(
                predictions=[[1, 2]],
                targets=[[1, 2]],
                mask=[[True, True]],
                loss=2.0,
            )
        )
        metric.update(
            TokenSequenceInput(
                predictions=[[1]],
                targets=[[1]],
                mask=[[True]],
                loss=5.0,
            )
        )

        assert metric.compute() == {"loss": 3.0}


class TestEmptyMetric:
    """Test EmptyMetric."""

    def test_empty_metric(self) -> None:
        """Test that empty metric does nothing."""
        metric = EmptyMetric()
        metric.reset()
        metric.update(None)
        assert metric.compute() == {}


class TestAverage:
    """Test Average metric."""

    def test_average_single_batch(self) -> None:
        """Test average with single batch."""
        metric = Average(name="loss")
        metric.update([1.0, 2.0, 3.0])
        result = metric.compute()
        assert result == {"loss": 2.0}

    def test_average_multiple_batches(self) -> None:
        """Test average with multiple batches."""
        metric = Average(name="loss")
        metric.update([1.0, 2.0])
        metric.update([3.0, 4.0])
        result = metric.compute()
        assert result == {"loss": 2.5}

    def test_average_reset(self) -> None:
        """Test reset functionality."""
        metric = Average(name="loss")
        metric.update([1.0, 2.0])
        metric.reset()
        metric.update([5.0, 6.0])
        result = metric.compute()
        assert result == {"loss": 5.5}

    def test_average_empty(self) -> None:
        """Test average with no data."""
        metric = Average(name="loss")
        result = metric.compute()
        assert result == {"loss": 0.0}


class TestBinaryAccuracy:
    """Test BinaryAccuracy metric."""

    @pytest.mark.parametrize(
        ("predictions", "targets", "expected"),
        [
            pytest.param([1, 1, 0, 0], [1, 1, 0, 0], 1.0, id="perfect"),
            pytest.param([1, 1, 0, 0], [1, 0, 1, 0], 0.5, id="half"),
            pytest.param([1, 1, 0, 0], [0, 0, 1, 1], 0.0, id="zero"),
        ],
    )
    def test_accuracy(self, predictions: list[int], targets: list[int], expected: float) -> None:
        """Test accuracy with various prediction patterns."""
        metric = BinaryAccuracy()
        inputs = ClassificationInput(predictions=predictions, targets=targets)
        metric.update(inputs)
        result = metric.compute()
        assert result == {"accuracy": expected}

    def test_input_preserves_label_type(self) -> None:
        metric = BinaryAccuracy[bool]()
        inputs = metric.Input(predictions=[True, False], targets=[False, False])
        assert_type(inputs, BinaryClassificationInput[bool])
        metric.update(inputs)
        assert metric.compute() == {"accuracy": 0.5}

    def test_multiple_batches(self) -> None:
        """Test with multiple batches."""
        metric = BinaryAccuracy()
        metric.update(ClassificationInput(predictions=[1, 1], targets=[1, 0]))
        metric.update(ClassificationInput(predictions=[0, 0], targets=[0, 1]))
        result = metric.compute()
        assert result == {"accuracy": 0.5}

    def test_reset(self) -> None:
        """Test reset functionality."""
        metric = BinaryAccuracy()
        metric.update(ClassificationInput(predictions=[1, 0], targets=[1, 1]))
        metric.reset()
        metric.update(ClassificationInput(predictions=[1, 1], targets=[1, 1]))
        result = metric.compute()
        assert result == {"accuracy": 1.0}


class TestBinaryFBeta:
    """Test BinaryFBeta metric."""

    def test_perfect_fbeta(self) -> None:
        """Test with perfect predictions."""
        metric = BinaryFBeta(beta=1.0)
        inputs = ClassificationInput(
            predictions=[1, 1, 0, 0],
            targets=[1, 1, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["fbeta"] == 1.0
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0

    def test_fbeta_with_fp_and_fn(self) -> None:
        """Test with false positives and false negatives."""
        metric = BinaryFBeta(beta=1.0)
        inputs = ClassificationInput(
            predictions=[1, 1, 0, 1],
            targets=[1, 0, 0, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        # TP=2, FP=1, FN=0
        # Precision = 2/3, Recall = 1.0
        # F1 = 2 * (2/3 * 1.0) / (2/3 + 1.0) = 2 * (2/3) / (5/3) = 4/5
        assert abs(result["precision"] - 2 / 3) < 1e-6
        assert result["recall"] == 1.0
        assert abs(result["fbeta"] - 0.8) < 1e-6

    def test_fbeta_different_beta_values(self) -> None:
        """Test with different beta values."""
        inputs = ClassificationInput(
            predictions=[1, 1, 0, 1],
            targets=[1, 0, 0, 1],
        )

        # F0.5 (emphasizes precision)
        metric_05 = BinaryFBeta(beta=0.5)
        metric_05.update(inputs)
        result_05 = metric_05.compute()

        # F1 (balanced)
        metric_10 = BinaryFBeta(beta=1.0)
        metric_10.update(inputs)
        result_10 = metric_10.compute()

        # F2 (emphasizes recall)
        metric_20 = BinaryFBeta(beta=2.0)
        metric_20.update(inputs)
        result_20 = metric_20.compute()

        # With high recall and lower precision, F2 > F1 > F0.5
        assert result_20["fbeta"] > result_10["fbeta"] > result_05["fbeta"]

    def test_fbeta_all_negative(self) -> None:
        """Test with all negative predictions."""
        metric = BinaryFBeta(beta=1.0)
        inputs = ClassificationInput(
            predictions=[0, 0, 0, 0],
            targets=[0, 0, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["fbeta"] == 0.0
        assert result["precision"] == 0.0
        assert result["recall"] == 0.0

    def test_reset(self) -> None:
        """Test reset functionality."""
        metric = BinaryFBeta(beta=1.0)
        metric.update(ClassificationInput(predictions=[1, 1], targets=[1, 0]))
        metric.reset()
        metric.update(ClassificationInput(predictions=[1, 1], targets=[1, 1]))
        result = metric.compute()
        assert result["fbeta"] == 1.0


class TestBinaryROCAUC:
    """Test BinaryROCAUC metric."""

    def test_perfect_roc_auc(self) -> None:
        """Test with perfect classification."""
        metric = BinaryROCAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 0, 0],
            scores=[0.9, 0.8, 0.3, 0.2],
            targets=[1, 1, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["roc_auc"] == 1.0

    def test_random_roc_auc(self) -> None:
        """Test with random-like classification."""
        metric = BinaryROCAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 0, 1, 0],
            scores=[0.6, 0.4, 0.6, 0.4],
            targets=[1, 0, 0, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        # Should be close to 0.5 for random
        assert 0.4 <= result["roc_auc"] <= 0.6

    def test_roc_auc_with_scores(self) -> None:
        """Test ROC AUC calculation with specific scores."""
        metric = BinaryROCAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 0, 1],
            scores=[0.9, 0.8, 0.3, 0.7],
            targets=[1, 0, 0, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        assert 0.0 <= result["roc_auc"] <= 1.0
        assert result["roc_auc"] == 0.75

    def test_roc_auc_multiple_batches(self) -> None:
        """Test with multiple batches."""
        metric = BinaryROCAUC()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 1],
                scores=[0.9, 0.8],
                targets=[1, 1],
            )
        )
        metric.update(
            BinaryClassificationInput(
                predictions=[0, 0],
                scores=[0.3, 0.2],
                targets=[0, 0],
            )
        )
        result = metric.compute()
        assert result["roc_auc"] == 1.0

    def test_roc_auc_empty(self) -> None:
        """Test with no data."""
        metric = BinaryROCAUC()
        result = metric.compute()
        assert result["roc_auc"] == 0.0

    def test_roc_auc_only_positives(self) -> None:
        """Test with only positive samples."""
        metric = BinaryROCAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 1],
            scores=[0.9, 0.8, 0.7],
            targets=[1, 1, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["roc_auc"] == 0.0

    def test_roc_auc_only_negatives(self) -> None:
        """Test with only negative samples."""
        metric = BinaryROCAUC()
        inputs = BinaryClassificationInput(
            predictions=[0, 0, 0],
            scores=[0.3, 0.2, 0.1],
            targets=[0, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["roc_auc"] == 0.0

    def test_reset(self) -> None:
        """Test reset functionality."""
        metric = BinaryROCAUC()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 0],
                scores=[0.8, 0.3],
                targets=[1, 0],
            )
        )
        metric.reset()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 1, 0, 0],
                scores=[0.9, 0.8, 0.3, 0.2],
                targets=[1, 1, 0, 0],
            )
        )
        result = metric.compute()
        assert result["roc_auc"] == 1.0

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    @pytest.mark.parametrize(
        ("targets", "scores", "predictions"),
        [
            pytest.param(
                [1, 0, 0, 1],
                [0.9, 0.8, 0.3, 0.7],
                [1, 1, 0, 1],
                id="basic",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.9, 0.8, 0.3, 0.2],
                [1, 1, 0, 0],
                id="perfect",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.2, 0.3, 0.8, 0.9],
                [1, 1, 0, 0],
                id="worst",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.9, 0.5, 0.5, 0.1],
                [1, 1, 1, 0],
                id="tied_scores",
            ),
            pytest.param(
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                [1] * 10,
                id="imbalanced",
            ),
            pytest.param(
                [1, 0, 1, 1, 0, 1, 0, 0, 1, 0],
                [0.8, 0.6, 0.75, 0.9, 0.4, 0.85, 0.3, 0.2, 0.7, 0.5],
                None,  # Will be computed from scores
                id="random",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.5, 0.5, 0.5, 0.5],
                [1, 1, 0, 0],
                id="all_same_scores",
            ),
            pytest.param(
                [1, 0, 1, 0],
                [0.6, 0.6, 0.4, 0.4],
                [1, 1, 0, 0],
                id="two_tied_groups",
            ),
            pytest.param(
                [0] * 99 + [1],
                [0.01 * i for i in range(100)],
                None,  # Will be computed from scores
                id="extreme_imbalance",
            ),
        ],
    )
    def test_roc_auc_vs_sklearn(
        self,
        targets: list[int],
        scores: list[float],
        predictions: list[int] | None,
    ) -> None:
        """Compare ROC-AUC with sklearn across various cases."""
        if predictions is None:
            predictions = [1 if s > 0.5 else 0 for s in scores]

        metric = BinaryROCAUC()
        inputs = BinaryClassificationInput(
            predictions=predictions,
            scores=scores,
            targets=targets,
        )
        metric.update(inputs)
        result = metric.compute()

        sklearn_result = roc_auc_score(targets, scores)
        assert abs(result["roc_auc"] - sklearn_result) < 1e-6

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_roc_auc_vs_sklearn_multiple_batches(self) -> None:
        """Compare with sklearn when data comes in batches."""
        # First batch
        targets1 = [1, 0, 1]
        scores1 = [0.9, 0.4, 0.8]

        # Second batch
        targets2 = [0, 1, 0, 1]
        scores2 = [0.3, 0.85, 0.2, 0.75]

        # Our implementation (batched)
        metric = BinaryROCAUC()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 0, 1],
                scores=scores1,
                targets=targets1,
            )
        )
        metric.update(
            BinaryClassificationInput(
                predictions=[0, 1, 0, 1],
                scores=scores2,
                targets=targets2,
            )
        )
        result = metric.compute()

        # sklearn (all at once)
        all_targets = targets1 + targets2
        all_scores = scores1 + scores2
        sklearn_result = roc_auc_score(all_targets, all_scores)

        assert abs(result["roc_auc"] - sklearn_result) < 1e-6


class TestBinaryPRAUC:
    """Test BinaryPRAUC metric."""

    def test_pr_auc_basic(self) -> None:
        """Test basic PR AUC calculation."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 0, 1],
            scores=[0.9, 0.8, 0.3, 0.7],
            targets=[1, 0, 0, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        assert 0.0 <= result["pr_auc"] <= 1.0

    def test_pr_auc_perfect(self) -> None:
        """Test with perfect classification."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 0, 0],
            scores=[0.9, 0.8, 0.3, 0.2],
            targets=[1, 1, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # PR AUC for perfect classification should be 1.0
        assert result["pr_auc"] == 1.0

    def test_pr_auc_worst(self) -> None:
        """Test with worst possible ranking."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 0, 0],
            scores=[0.2, 0.3, 0.8, 0.9],
            targets=[1, 1, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # PR AUC should be low when positives are ranked lowest
        assert 0.0 <= result["pr_auc"] <= 0.5

    def test_pr_auc_empty(self) -> None:
        """Test with no data."""
        metric = BinaryPRAUC()
        result = metric.compute()
        assert result["pr_auc"] == 0.0

    def test_pr_auc_no_positives(self) -> None:
        """Test with no positive samples."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[0, 0, 0],
            scores=[0.3, 0.2, 0.1],
            targets=[0, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["pr_auc"] == 0.0

    def test_pr_auc_multiple_batches(self) -> None:
        """Test with multiple batches."""
        metric = BinaryPRAUC()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 1],
                scores=[0.9, 0.8],
                targets=[1, 0],
            )
        )
        metric.update(
            BinaryClassificationInput(
                predictions=[0, 1],
                scores=[0.3, 0.7],
                targets=[0, 1],
            )
        )
        result = metric.compute()
        assert 0.0 <= result["pr_auc"] <= 1.0

    def test_reset(self) -> None:
        """Test reset functionality."""
        metric = BinaryPRAUC()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 0],
                scores=[0.8, 0.3],
                targets=[0, 1],
            )
        )
        first_result = metric.compute()

        metric.reset()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 1, 0, 0],
                scores=[0.9, 0.8, 0.3, 0.2],
                targets=[1, 1, 0, 0],
            )
        )
        second_result = metric.compute()

        # Results should be different and second should be better (perfect = 1.0)
        assert first_result["pr_auc"] != second_result["pr_auc"]
        assert second_result["pr_auc"] == 1.0

    def test_pr_auc_with_tied_scores(self) -> None:
        """Test with samples that have identical scores."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 1, 0],
            scores=[0.9, 0.5, 0.5, 0.1],  # Two samples with score 0.5
            targets=[1, 1, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # Should handle ties correctly
        assert 0.0 <= result["pr_auc"] <= 1.0

    def test_pr_auc_imbalanced_dataset(self) -> None:
        """Test with highly imbalanced dataset (1 positive, many negatives)."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 0, 0, 0, 0],
            scores=[0.9, 0.8, 0.7, 0.6, 0.5],
            targets=[1, 0, 0, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # With perfect ranking of the single positive, PR AUC should be 1.0
        assert result["pr_auc"] == 1.0

    def test_pr_auc_all_same_scores(self) -> None:
        """Test when all samples have the same score."""
        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=[1, 1, 0, 0],
            scores=[0.5, 0.5, 0.5, 0.5],
            targets=[1, 1, 0, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # Should handle this edge case without error
        assert 0.0 <= result["pr_auc"] <= 1.0

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    @pytest.mark.parametrize(
        ("targets", "scores", "predictions"),
        [
            pytest.param(
                [1, 0, 0, 1],
                [0.9, 0.8, 0.3, 0.7],
                [1, 1, 0, 1],
                id="basic",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.9, 0.8, 0.3, 0.2],
                [1, 1, 0, 0],
                id="perfect",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.2, 0.3, 0.8, 0.9],
                [1, 1, 0, 0],
                id="worst",
            ),
            pytest.param(
                [1, 1, 0, 0],
                [0.9, 0.5, 0.5, 0.1],
                [1, 1, 1, 0],
                id="tied_scores",
            ),
            pytest.param(
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                [1] * 10,
                id="imbalanced",
            ),
            pytest.param(
                [1, 0, 1, 1, 0, 1, 0, 0, 1, 0],
                [0.8, 0.6, 0.75, 0.9, 0.4, 0.85, 0.3, 0.2, 0.7, 0.5],
                None,  # Will be computed from scores
                id="random",
            ),
        ],
    )
    def test_pr_auc_vs_sklearn(
        self,
        targets: list[int],
        scores: list[float],
        predictions: list[int] | None,
    ) -> None:
        """Compare PR-AUC with sklearn across various cases."""
        if predictions is None:
            predictions = [1 if s > 0.5 else 0 for s in scores]

        metric = BinaryPRAUC()
        inputs = BinaryClassificationInput(
            predictions=predictions,
            scores=scores,
            targets=targets,
        )
        metric.update(inputs)
        result = metric.compute()

        sklearn_result = average_precision_score(targets, scores)
        assert abs(result["pr_auc"] - sklearn_result) < 1e-6

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_pr_auc_vs_sklearn_multiple_batches(self) -> None:
        """Compare with sklearn when data comes in batches."""
        # First batch
        targets1 = [1, 0, 1]
        scores1 = [0.9, 0.4, 0.8]

        # Second batch
        targets2 = [0, 1, 0, 1]
        scores2 = [0.3, 0.85, 0.2, 0.75]

        # Our implementation (batched)
        metric = BinaryPRAUC()
        metric.update(
            BinaryClassificationInput(
                predictions=[1, 0, 1],
                scores=scores1,
                targets=targets1,
            )
        )
        metric.update(
            BinaryClassificationInput(
                predictions=[0, 1, 0, 1],
                scores=scores2,
                targets=targets2,
            )
        )
        result = metric.compute()

        # sklearn (all at once)
        all_targets = targets1 + targets2
        all_scores = scores1 + scores2
        sklearn_result = average_precision_score(all_targets, all_scores)

        assert abs(result["pr_auc"] - sklearn_result) < 1e-6


class TestMulticlassAccuracy:
    """Test MulticlassAccuracy metric."""

    def test_micro_perfect_accuracy(self) -> None:
        """Test micro average with perfect predictions."""
        metric = MulticlassAccuracy(average="micro")
        inputs = ClassificationInput(
            predictions=[0, 1, 2, 1],
            targets=[0, 1, 2, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"accuracy": 1.0}

    def test_micro_partial_accuracy(self) -> None:
        """Test micro average with partial accuracy."""
        metric = MulticlassAccuracy(average="micro")
        inputs = ClassificationInput(
            predictions=[0, 1, 2, 1],
            targets=[0, 1, 1, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"accuracy": 0.75}

    def test_macro_accuracy(self) -> None:
        """Test macro average."""
        metric = MulticlassAccuracy(average="macro")
        inputs = ClassificationInput(
            predictions=[0, 0, 1, 1, 2, 2],
            targets=[0, 1, 1, 2, 2, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # Class 0: 1/2, Class 1: 1/2, Class 2: 1/2
        # Macro: (1/2 + 1/2 + 1/2) / 3 = 0.5
        assert result == {"accuracy": 0.5}

    def test_string_labels(self) -> None:
        """Test with string labels."""
        metric = MulticlassAccuracy(average="micro")
        inputs = ClassificationInput(
            predictions=["cat", "dog", "bird"],
            targets=["cat", "dog", "bird"],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"accuracy": 1.0}

    def test_reset(self) -> None:
        """Test reset functionality."""
        metric = MulticlassAccuracy(average="micro")
        metric.update(ClassificationInput(predictions=[0, 1], targets=[0, 0]))
        metric.reset()
        metric.update(ClassificationInput(predictions=[0, 1], targets=[0, 1]))
        result = metric.compute()
        assert result == {"accuracy": 1.0}


class TestMulticlassFBeta:
    """Test MulticlassFBeta metric."""

    def test_micro_perfect_fbeta(self) -> None:
        """Test micro average with perfect predictions."""
        metric = MulticlassFBeta(beta=1.0, average="micro")
        inputs = ClassificationInput(
            predictions=[0, 1, 2, 1],
            targets=[0, 1, 2, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["fbeta"] == 1.0
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0

    def test_micro_partial_fbeta(self) -> None:
        """Test micro average with partial accuracy."""
        metric = MulticlassFBeta(beta=1.0, average="micro")
        inputs = ClassificationInput(
            predictions=[0, 1, 2, 1],
            targets=[0, 1, 1, 1],
        )
        metric.update(inputs)
        result = metric.compute()
        # TP=3, FP=1, FN=1 globally
        # Precision = 3/4, Recall = 3/4
        assert abs(result["precision"] - 0.75) < 1e-6
        assert abs(result["recall"] - 0.75) < 1e-6

    def test_macro_fbeta(self) -> None:
        """Test macro average."""
        metric = MulticlassFBeta(beta=1.0, average="macro")
        inputs = ClassificationInput(
            predictions=[0, 0, 1, 1, 2, 2],
            targets=[0, 1, 1, 2, 2, 0],
        )
        metric.update(inputs)
        result = metric.compute()
        # Each class has precision and recall computed separately
        assert 0.0 <= result["fbeta"] <= 1.0
        assert 0.0 <= result["precision"] <= 1.0
        assert 0.0 <= result["recall"] <= 1.0

    def test_different_beta_values(self) -> None:
        """Test with different beta values."""
        inputs = ClassificationInput(
            predictions=[0, 1, 2, 1],
            targets=[0, 1, 1, 1],
        )

        metric_05 = MulticlassFBeta(beta=0.5, average="micro")
        metric_05.update(inputs)
        result_05 = metric_05.compute()

        metric_10 = MulticlassFBeta(beta=1.0, average="micro")
        metric_10.update(inputs)
        result_10 = metric_10.compute()

        metric_20 = MulticlassFBeta(beta=2.0, average="micro")
        metric_20.update(inputs)
        result_20 = metric_20.compute()

        # All should be valid F-beta scores
        for result in [result_05, result_10, result_20]:
            assert 0.0 <= result["fbeta"] <= 1.0

    def test_reset(self) -> None:
        """Test reset functionality."""
        metric = MulticlassFBeta(beta=1.0, average="micro")
        metric.update(ClassificationInput(predictions=[0, 1], targets=[0, 0]))
        metric.reset()
        metric.update(ClassificationInput(predictions=[0, 1], targets=[0, 1]))
        result = metric.compute()
        assert result["fbeta"] == 1.0


class TestMultilabelAccuracy:
    """Test MultilabelAccuracy metric."""

    def test_subset_perfect_accuracy(self) -> None:
        """Test subset mode with perfect predictions."""
        metric = MultilabelAccuracy(mode="subset")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1, 2], [0]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"accuracy": 1.0}

    def test_subset_partial_accuracy(self) -> None:
        """Test subset mode with partial matches."""
        metric = MultilabelAccuracy(mode="subset")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1], [0, 2]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        # Only first instance is exact match
        assert result["accuracy"] == 1 / 3

    def test_samples_micro_perfect_accuracy(self) -> None:
        """Test samples mode with micro averaging, perfect predictions."""
        metric = MultilabelAccuracy(mode="samples", average="micro")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1, 2], [0]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"accuracy": 1.0}

    def test_samples_micro_partial_accuracy(self) -> None:
        """Test samples mode with micro averaging, partial accuracy."""
        metric = MultilabelAccuracy(mode="samples", average="micro")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1], [0, 2]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        # All labels: {0, 1, 2}
        # Instance 0: pred={0,1}, target={0,1} -> all 3 labels correct (0✓, 1✓, 2✓)
        # Instance 1: pred={1}, target={1,2} -> 2 correct (0✓, 1✓, 2✗)
        # Instance 2: pred={0,2}, target={0} -> 2 correct (0✓, 1✓, 2✗)
        # Total: 7/9
        assert abs(result["accuracy"] - 7 / 9) < 1e-6

    def test_samples_macro_accuracy(self) -> None:
        """Test samples mode with macro averaging."""
        metric = MultilabelAccuracy(mode="samples", average="macro")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1], [0, 2]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        # Label 0: 3/3 correct = 1.0
        # Label 1: 3/3 correct = 1.0
        # Label 2: 1/3 correct = 0.333
        # Macro: (1.0 + 1.0 + 0.333) / 3 = 0.778
        assert abs(result["accuracy"] - 7 / 9) < 1e-6

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_subset_vs_sklearn(self) -> None:
        """Compare subset mode with sklearn accuracy_score."""
        from sklearn.metrics import accuracy_score

        predictions = [[0, 1], [1], [0, 2], [0, 1]]
        targets = [[0, 1], [1, 2], [0], [0, 1]]

        # Our implementation
        metric = MultilabelAccuracy(mode="subset")
        metric.update(ClassificationInput(predictions=predictions, targets=targets))
        result = metric.compute()

        # sklearn implementation (requires indicator format)
        y_true = [[1, 1, 0], [0, 1, 1], [1, 0, 0], [1, 1, 0]]
        y_pred = [[1, 1, 0], [0, 1, 0], [1, 0, 1], [1, 1, 0]]
        sklearn_result = accuracy_score(y_true, y_pred)

        assert abs(result["accuracy"] - sklearn_result) < 1e-6

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_samples_vs_sklearn_hamming(self) -> None:
        """Compare samples mode with sklearn hamming loss."""
        from sklearn.metrics import hamming_loss

        predictions = [[0, 1], [1], [0, 2]]
        targets = [[0, 1], [1, 2], [0]]

        # Our implementation
        metric = MultilabelAccuracy(mode="samples", average="micro")
        metric.update(ClassificationInput(predictions=predictions, targets=targets))
        result = metric.compute()

        # sklearn implementation
        y_true = [[1, 1, 0], [0, 1, 1], [1, 0, 0]]
        y_pred = [[1, 1, 0], [0, 1, 0], [1, 0, 1]]
        sklearn_accuracy = 1 - hamming_loss(y_true, y_pred)

        assert abs(result["accuracy"] - sklearn_accuracy) < 1e-6


class TestMultilabelFBeta:
    """Test MultilabelFBeta metric."""

    def test_micro_perfect_fbeta(self) -> None:
        """Test micro average with perfect predictions."""
        metric = MultilabelFBeta(beta=1.0, average="micro")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1, 2], [0]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result["fbeta"] == 1.0
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0

    def test_micro_partial_fbeta(self) -> None:
        """Test micro average with partial matches."""
        metric = MultilabelFBeta(beta=1.0, average="micro")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1], [0, 2]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        # All labels: {0, 1, 2}
        # Instance 0: TP={0,1}, FP={}, FN={}
        # Instance 1: TP={1}, FP={}, FN={2}
        # Instance 2: TP={0}, FP={2}, FN={}
        # Total: TP=4, FP=1, FN=1
        # Precision = 4/5, Recall = 4/5, F1 = 4/5
        assert abs(result["precision"] - 4 / 5) < 1e-6
        assert abs(result["recall"] - 4 / 5) < 1e-6
        assert abs(result["fbeta"] - 4 / 5) < 1e-6

    def test_macro_fbeta(self) -> None:
        """Test macro average."""
        metric = MultilabelFBeta(beta=1.0, average="macro")
        inputs = ClassificationInput(
            predictions=[[0, 1], [1], [0, 2]],
            targets=[[0, 1], [1, 2], [0]],
        )
        metric.update(inputs)
        result = metric.compute()
        # Label 0: TP=2, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
        # Label 1: TP=2, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
        # Label 2: TP=0, FP=1, FN=1 -> P=0.0, R=0.0, F1=0.0
        # Macro: (1.0 + 1.0 + 0.0) / 3 = 0.667
        assert abs(result["fbeta"] - 2 / 3) < 1e-6
        assert abs(result["precision"] - 2 / 3) < 1e-6
        assert abs(result["recall"] - 2 / 3) < 1e-6

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_vs_sklearn_micro(self) -> None:
        """Compare micro mode with sklearn f1_score."""
        from sklearn.metrics import f1_score, precision_score, recall_score

        predictions = [[0, 1], [1], [0, 2]]
        targets = [[0, 1], [1, 2], [0]]

        # Our implementation
        metric = MultilabelFBeta(beta=1.0, average="micro")
        metric.update(ClassificationInput(predictions=predictions, targets=targets))
        result = metric.compute()

        # sklearn implementation
        y_true = [[1, 1, 0], [0, 1, 1], [1, 0, 0]]
        y_pred = [[1, 1, 0], [0, 1, 0], [1, 0, 1]]
        sklearn_f1 = f1_score(y_true, y_pred, average="micro")
        sklearn_precision = precision_score(y_true, y_pred, average="micro", zero_division=0)
        sklearn_recall = recall_score(y_true, y_pred, average="micro", zero_division=0)

        assert abs(result["fbeta"] - sklearn_f1) < 1e-6
        assert abs(result["precision"] - sklearn_precision) < 1e-6
        assert abs(result["recall"] - sklearn_recall) < 1e-6

    @pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
    def test_vs_sklearn_macro(self) -> None:
        """Compare macro mode with sklearn f1_score."""
        from sklearn.metrics import f1_score, precision_score, recall_score

        predictions = [[0, 1], [1], [0, 2]]
        targets = [[0, 1], [1, 2], [0]]

        # Our implementation
        metric = MultilabelFBeta(beta=1.0, average="macro")
        metric.update(ClassificationInput(predictions=predictions, targets=targets))
        result = metric.compute()

        # sklearn implementation
        y_true = [[1, 1, 0], [0, 1, 1], [1, 0, 0]]
        y_pred = [[1, 1, 0], [0, 1, 0], [1, 0, 1]]
        sklearn_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        sklearn_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        sklearn_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

        assert abs(result["fbeta"] - sklearn_f1) < 1e-6
        assert abs(result["precision"] - sklearn_precision) < 1e-6
        assert abs(result["recall"] - sklearn_recall) < 1e-6


class TestRegressionMetrics:
    """Test regression metrics."""

    def test_mean_squared_error(self) -> None:
        """Test MSE calculation."""
        metric = MeanSquaredError()
        inputs = RegressionInput(
            predictions=[1.0, 2.0, 3.0],
            targets=[1.0, 2.0, 3.0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"mean_squared_error": 0.0}

    def test_mean_squared_error_with_errors(self) -> None:
        """Test MSE with non-zero errors."""
        metric = MeanSquaredError()
        inputs = RegressionInput(
            predictions=[1.0, 2.0, 3.0],
            targets=[2.0, 2.0, 2.0],
        )
        metric.update(inputs)
        result = metric.compute()
        # MSE = ((1-2)^2 + (2-2)^2 + (3-2)^2) / 3 = (1 + 0 + 1) / 3 = 2/3
        assert abs(result["mean_squared_error"] - 2 / 3) < 1e-6

    def test_mean_absolute_error(self) -> None:
        """Test MAE calculation."""
        metric = MeanAbsoluteError()
        inputs = RegressionInput(
            predictions=[1.0, 2.0, 3.0],
            targets=[1.0, 2.0, 3.0],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"mean_absolute_error": 0.0}

    def test_mean_absolute_error_with_errors(self) -> None:
        """Test MAE with non-zero errors."""
        metric = MeanAbsoluteError()
        inputs = RegressionInput(
            predictions=[1.0, 2.0, 3.0],
            targets=[2.0, 2.0, 2.0],
        )
        metric.update(inputs)
        result = metric.compute()
        # MAE = (|1-2| + |2-2| + |3-2|) / 3 = (1 + 0 + 1) / 3 = 2/3
        assert abs(result["mean_absolute_error"] - 2 / 3) < 1e-6

    def test_regression_multiple_batches(self) -> None:
        """Test with multiple batches."""
        metric = MeanSquaredError()
        metric.update(RegressionInput(predictions=[1.0, 2.0], targets=[1.0, 2.0]))
        metric.update(RegressionInput(predictions=[3.0, 4.0], targets=[3.0, 5.0]))
        result = metric.compute()
        # MSE = (0 + 0 + 0 + 1) / 4 = 0.25
        assert result == {"mean_squared_error": 0.25}

    def test_regression_reset(self) -> None:
        """Test reset functionality."""
        metric = MeanAbsoluteError()
        metric.update(RegressionInput(predictions=[1.0, 2.0], targets=[2.0, 3.0]))
        metric.reset()
        metric.update(RegressionInput(predictions=[1.0, 2.0], targets=[1.0, 2.0]))
        result = metric.compute()
        assert result == {"mean_absolute_error": 0.0}


class TestRankingMetrics:
    """Test ranking metrics."""

    def test_mean_average_precision_perfect(self) -> None:
        """Test MAP with perfect ranking."""
        metric = MeanAveragePrecision()
        inputs = RankingInput(
            predictions=[{"doc1": 1.0, "doc2": 0.8, "doc3": 0.6}],
            targets=[["doc1", "doc2", "doc3"]],
        )
        metric.update(inputs)
        result = metric.compute()
        # AP = (1/1 + 2/2 + 3/3) / 3 = 1.0
        assert result == {"mean_average_precision": 1.0}

    def test_mean_average_precision_partial(self) -> None:
        """Test MAP with partial relevance."""
        metric = MeanAveragePrecision()
        inputs = RankingInput(
            predictions=[{"doc1": 1.0, "doc2": 0.8, "doc3": 0.6}],
            targets=[["doc1", "doc3"]],
        )
        metric.update(inputs)
        result = metric.compute()
        # AP = (1/1 + 2/3) / 2 = (1 + 2/3) / 2 = 5/6 H 0.833
        assert abs(result["mean_average_precision"] - 5 / 6) < 1e-6

    def test_mean_average_precision_multiple_queries(self) -> None:
        """Test MAP with multiple queries."""
        metric = MeanAveragePrecision()
        inputs = RankingInput(
            predictions=[
                {"doc1": 1.0, "doc2": 0.8},
                {"doc3": 1.0, "doc4": 0.8},
            ],
            targets=[["doc1"], ["doc3"]],
        )
        metric.update(inputs)
        result = metric.compute()
        # AP for query 1 = 1/1 = 1.0
        # AP for query 2 = 1/1 = 1.0
        # MAP = (1.0 + 1.0) / 2 = 1.0
        assert result == {"mean_average_precision": 1.0}

    def test_ndcg_perfect(self) -> None:
        """Test NDCG with perfect ranking."""
        metric = NDCG(k=3)
        inputs = RankingInput(
            predictions=[{"doc1": 1.0, "doc2": 0.8, "doc3": 0.6}],
            targets=[["doc1", "doc2", "doc3"]],
        )
        metric.update(inputs)
        result = metric.compute()
        assert result == {"ndcg": 1.0}

    def test_ndcg_partial(self) -> None:
        """Test NDCG with non-perfect ranking."""
        metric = NDCG(k=3)
        inputs = RankingInput(
            predictions=[{"doc1": 1.0, "doc2": 0.8, "doc3": 0.6, "doc4": 0.4}],
            targets=[["doc3", "doc4"]],
        )
        metric.update(inputs)
        result = metric.compute()
        # With relevant docs ranked 3rd and 4th, NDCG should be less than 1
        assert 0.0 < result["ndcg"] < 1.0

    def test_ndcg_with_k_limit(self) -> None:
        """Test NDCG with k limit."""
        metric = NDCG(k=2)
        inputs = RankingInput(
            predictions=[{"doc1": 1.0, "doc2": 0.8, "doc3": 0.6, "doc4": 0.4}],
            targets=[["doc1", "doc2", "doc3", "doc4"]],
        )
        metric.update(inputs)
        result = metric.compute()
        # Only considers top 2 documents
        assert result["ndcg"] == 1.0

    def test_ranking_reset(self) -> None:
        """Test reset functionality."""
        metric = MeanAveragePrecision()
        metric.update(
            RankingInput(
                predictions=[{"doc1": 1.0, "doc2": 0.8}],
                targets=[["doc2"]],
            )
        )
        metric.reset()
        metric.update(
            RankingInput(
                predictions=[{"doc1": 1.0, "doc2": 0.8}],
                targets=[["doc1"]],
            )
        )
        result = metric.compute()
        assert result == {"mean_average_precision": 1.0}


@pytest.mark.parametrize("average", ["micro", "macro"])
def test_multilabel_accuracy_is_independent_of_batching(average) -> None:
    metric = MultilabelAccuracy(mode="samples", average=average)
    metric.update(ClassificationInput([["A"], []], [["A"], ["B"]]))
    assert metric.compute()["accuracy"] == 0.75
    metric.reset()
    metric.update(ClassificationInput([[]], [["B"]]))
    metric.update(ClassificationInput([["A"]], [["A"]]))
    assert metric.compute()["accuracy"] == 0.75


@pytest.mark.parametrize("metric_type", [TokenSequenceAccuracy, TokenSequenceExactMatch, TokenSequenceLoss])
def test_invalid_sequences_leave_metrics_unchanged(metric_type) -> None:
    metric = metric_type()
    metric.update(TokenSequenceInput([[1]], [[1]], [[True]], loss=1.0))
    before = metric.compute()
    for predictions in ([[0]], [[0], [1, 2]]):
        with pytest.raises(ValueError, match="matching"):
            metric.update(TokenSequenceInput(predictions, [[1], [2]], [[True], [True]], loss=2.0))
        assert metric.compute() == before
