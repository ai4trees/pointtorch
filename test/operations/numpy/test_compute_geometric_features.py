"""Tests for pointtorch.operations.numpy.compute_geometric_features."""

from typing import List, Literal

import numpy as np
import pytest

from pointtorch.operations.numpy import compute_geometric_features
from pointtorch.type_aliases import FloatArray

FeatureName = Literal["linearity", "planarity", "sphericity", "verticality"]


class TestComputeGeometricFeatures:
    """Tests for pointtorch.operations.numpy.compute_geometric_features."""

    def _naive_compute_geometric_features(
        self, coords: FloatArray, search_radius: float, feature_names: List[FeatureName]
    ) -> FloatArray:
        """
        Naive per-point implementation of the geometric feature computation to compute expected results.

        Returns:
            Expected features.
        """

        expected_features = np.empty((len(coords), len(feature_names)), dtype=np.float64)
        for point_index, point_coords in enumerate(coords):
            neighbor_coords = coords[np.linalg.norm(coords - point_coords, axis=1) <= search_radius]
            eigenvalues, eigenvectors = np.linalg.eigh(np.cov(neighbor_coords, rowvar=False, bias=True))
            eigenvalues = np.clip(eigenvalues, 0, None)
            smallest, middle, largest = eigenvalues
            expected_values = {
                "linearity": (largest - middle) / largest,
                "planarity": (middle - smallest) / largest,
                "sphericity": smallest / largest,
                "verticality": 1 - np.abs(eigenvectors[2, 0]),
            }
            expected_features[point_index] = [expected_values[name] for name in feature_names]
        return expected_features

    @pytest.mark.parametrize(
        "coords, feature_names, expected_feature_values",
        [
            # horizontal plane
            (
                np.array([[x, y, 0] for x in range(5) for y in range(5)], dtype=np.float64),
                ["linearity", "planarity", "sphericity", "verticality"],
                [0.0, 1.0, 0.0, 0.0],
            ),
            # vertical plane
            (
                np.array([[x, 0, z] for x in range(5) for z in range(5)], dtype=np.float64),
                ["planarity", "verticality"],
                [1.0, 1.0],
            ),
            # straight line
            (
                np.array([[x, 2 * x, 3 * x] for x in range(5)], dtype=np.float64),
                ["linearity", "planarity", "sphericity"],
                [1.0, 0.0, 0.0],
            ),
            # cube
            (
                np.array([[x, y, z] for x in range(5) for y in range(5) for z in range(5)], dtype=np.float64),
                ["sphericity", "linearity", "planarity"],
                [1.0, 0.0, 0.0],
            ),
        ],
    )
    def test_ideal_shapes(
        self, coords: FloatArray, feature_names: List[FeatureName], expected_feature_values: List[float]
    ):
        features = compute_geometric_features(coords, search_radius=100, feature_names=feature_names)

        expected_features = np.tile(np.array(expected_feature_values), (len(coords), 1))
        np.testing.assert_allclose(features, expected_features, atol=1e-10)

    @pytest.mark.parametrize("batch_size", [1, 7, 20000])
    @pytest.mark.parametrize("coordinate_offset", [0.0, 1e5])
    def test_random_points(self, batch_size: int, coordinate_offset: float):
        random_generator = np.random.default_rng(0)
        coords = random_generator.uniform(0, 3, (200, 3))
        feature_names: List[FeatureName] = ["verticality", "linearity", "sphericity", "planarity"]
        search_radius = 1.0

        expected_features = self._naive_compute_geometric_features(coords, search_radius, feature_names)
        features = compute_geometric_features(
            coords + coordinate_offset, search_radius=search_radius, feature_names=feature_names, batch_size=batch_size
        )

        assert features.shape == (len(coords), len(feature_names))
        assert features.dtype == np.float64
        np.testing.assert_allclose(features, expected_features, atol=1e-6)

    def test_float32_input(self):
        random_generator = np.random.default_rng(1)
        coords = random_generator.uniform(0, 3, (100, 3)).astype(np.float32)
        feature_names: List[FeatureName] = ["linearity", "verticality"]

        expected_features = compute_geometric_features(
            coords.astype(np.float64), search_radius=1.0, feature_names=feature_names
        )
        features = compute_geometric_features(coords, search_radius=1.0, feature_names=feature_names)

        assert features.dtype == np.float32
        np.testing.assert_array_equal(features, expected_features.astype(np.float32))

    def test_degenerate_neighborhoods(self):
        coords = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 0], [20, 0, 0], [20, 1, 0], [20, 0, 1]], dtype=np.float64)
        feature_names = ["linearity", "planarity", "sphericity", "verticality"]

        features = compute_geometric_features(coords, search_radius=2, feature_names=feature_names)

        # isolated point and duplicate points
        assert np.isnan(features[:3]).all()
        assert not np.isnan(features[3:]).any()

    def test_empty_input(self):
        features = compute_geometric_features(
            np.empty((0, 3), dtype=np.float64), search_radius=1, feature_names=["linearity", "verticality"]
        )

        assert features.shape == (0, 2)

    @pytest.mark.parametrize(
        "coords, search_radius, feature_names, batch_size",
        [
            (np.zeros((5, 4)), 1.0, ["linearity"], 10),
            (np.zeros(5), 1.0, ["linearity"], 10),
            (np.zeros((5, 3)), 0.0, ["linearity"], 10),
            (np.zeros((5, 3)), 1.0, ["linearity"], 0),
            (np.zeros((5, 3)), 1.0, ["linearity", "omnivariance"], 10),
        ],
    )
    def test_invalid_inputs(self, coords: FloatArray, search_radius: float, feature_names: List[str], batch_size: int):
        with pytest.raises(ValueError):
            compute_geometric_features(
                coords,
                search_radius=search_radius,
                feature_names=feature_names,  # type: ignore[arg-type]
                batch_size=batch_size,
            )
