"""Computation of geometric point features from the covariance of local point neighborhoods."""

__all__ = ["compute_geometric_features"]

from typing import Literal, Sequence, get_args

import numpy as np
from scipy.spatial import KDTree

from pointtorch.type_aliases import FloatArray

GeometricFeatureName = Literal["linearity", "planarity", "sphericity", "verticality"]


def compute_geometric_features(
    coords: FloatArray,
    search_radius: float,
    feature_names: Sequence[GeometricFeatureName],
    batch_size: int = 20000,
) -> FloatArray:
    r"""
    Computes geometric point features from the eigenvalues and eigenvectors of the covariance matrix of each point's
    radius neighborhood. The neighborhood of a point includes the point itself. Let
    :math:`\lambda_1 \geq \lambda_2 \geq \lambda_3 \geq 0` be the eigenvalues of the covariance matrix and :math:`e_3`
    the eigenvector corresponding to :math:`\lambda_3`. The following features are supported:

    - :code:`"linearity"`: :math:`(\lambda_1 - \lambda_2) / \lambda_1`
    - :code:`"planarity"`: :math:`(\lambda_2 - \lambda_3) / \lambda_1`
    - :code:`"sphericity"`: :math:`\lambda_3 / \lambda_1`
    - :code:`"verticality"`: :math:`1 - |e_{3,z}|`

    For points whose neighborhood consists of only one distinct position, all features are set to NaN.

    Args:
        coords: Coordinates of the points.
        search_radius: Radius of the neighborhood around each point.
        feature_names: Names of the features to compute. The features are returned in the given order.
        batch_size: Number of query points for which the neighborhoods are processed at once. Larger values speed up
            the computation but increase the memory consumption, which is proportional to the batch size times the
            average number of neighbors. Defaults to :code:`20000`.

    Returns:
        The computed features. The computation is carried out in double precision. If :code:`coords` is a float32
        array, the features are returned as float32 array, otherwise as float64 array.

    Raises:
        ValueError: If :code:`coords` does not have shape :math:`(N, 3)`, if :code:`search_radius` or
            :code:`batch_size` is not positive, or if :code:`feature_names` contains an unsupported feature name.

    Shape:
        - :code:`coords`: :math:`(N, 3)`
        - Output: :math:`(N, F)`

          | where
          |
          | :math:`N` = number of points
          | :math:`F` = number of features
    """

    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"The coords array must have shape (N, 3), but has shape {coords.shape}.")
    if search_radius <= 0:
        raise ValueError(f"The search radius must be positive, but is {search_radius}.")
    if batch_size <= 0:
        raise ValueError(f"The batch size must be positive, but is {batch_size}.")
    unsupported_feature_names = [name for name in feature_names if name not in get_args(GeometricFeatureName)]
    if len(unsupported_feature_names) > 0:
        raise ValueError(
            f"Unsupported feature names: {unsupported_feature_names}. "
            + f"Supported names are {get_args(GeometricFeatureName)}."
        )

    # the features are computed in double precision but returned in the precision of the input
    output_dtype = np.float32 if coords.dtype == np.float32 else np.float64
    coords = coords.astype(np.float64, copy=False)
    features = np.empty((len(coords), len(feature_names)), dtype=output_dtype)

    if len(coords) == 0:
        return features

    kd_tree = KDTree(coords)

    for batch_start in range(0, len(coords), batch_size):
        batch_end = min(batch_start + batch_size, len(coords))
        covariances = _compute_neighborhood_covariances(coords, kd_tree, batch_start, batch_end, search_radius)
        features[batch_start:batch_end] = _compute_features_from_covariances(covariances, feature_names)

    return features


def _compute_neighborhood_covariances(  # pylint: disable=too-many-locals
    coords: FloatArray, kd_tree: KDTree, batch_start: int, batch_end: int, search_radius: float
) -> FloatArray:
    r"""
    Computes the covariance matrix of the radius neighborhood of each point in a batch of query points.

    Args:
        coords: Coordinates of all points.
        kd_tree: KD-tree built from :code:`coords`.
        batch_start: Index of the first query point of the batch.
        batch_end: Index after the last query point of the batch.
        search_radius: Radius of the neighborhood around each point.

    Returns:
        The covariance matrix of each query point's neighborhood.

    Shape:
        - :code:`coords`: :math:`(N, 3)`
        - Output: :math:`(B, 3, 3)`

          | where
          |
          | :math:`N` = number of points
          | :math:`B` = batch size
    """

    query_coords = coords[batch_start:batch_end]
    num_query_points = len(query_coords)

    neighbor_pairs = KDTree(query_coords).sparse_distance_matrix(kd_tree, search_radius, output_type="ndarray")
    query_indices = neighbor_pairs["i"]
    neighbor_indices = neighbor_pairs["j"]

    num_neighbors = np.bincount(query_indices, minlength=num_query_points)

    # the neighbor coordinates are centered at the query point to avoid a loss of precision for large coordinates
    neighbor_offsets = coords[neighbor_indices] - query_coords[query_indices]

    mean_offsets = np.empty((num_query_points, 3), dtype=np.float64)
    for dimension in range(3):
        mean_offsets[:, dimension] = (
            np.bincount(query_indices, weights=neighbor_offsets[:, dimension], minlength=num_query_points)
            / num_neighbors
        )

    covariances = np.empty((num_query_points, 3, 3), dtype=np.float64)
    for row in range(3):
        for column in range(row, 3):
            second_moments = (
                np.bincount(
                    query_indices,
                    weights=neighbor_offsets[:, row] * neighbor_offsets[:, column],
                    minlength=num_query_points,
                )
                / num_neighbors
            )
            covariances[:, row, column] = second_moments - mean_offsets[:, row] * mean_offsets[:, column]
            covariances[:, column, row] = covariances[:, row, column]

    return covariances


def _compute_features_from_covariances(
    covariances: FloatArray, feature_names: Sequence[GeometricFeatureName]
) -> FloatArray:
    r"""
    Computes geometric features from the eigenvalues and eigenvectors of neighborhood covariance matrices.

    Args:
        covariances: Covariance matrices of the point neighborhoods.
        feature_names: Names of the features to compute.

    Returns:
        The computed features. All features of neighborhoods with a covariance matrix of zero are set to NaN.

    Shape:
        - :code:`covariances`: :math:`(N, 3, 3)`
        - Output: :math:`(N, F)`

          | where
          |
          | :math:`N` = number of points
          | :math:`F` = number of features
    """

    eigenvalues, eigenvectors = np.linalg.eigh(covariances)
    # eigh returns the eigenvalues in ascending order, rounding errors can make them slightly negative
    eigenvalues = np.clip(eigenvalues, 0, None)
    smallest_eigenvalues = eigenvalues[:, 0]
    middle_eigenvalues = eigenvalues[:, 1]
    largest_eigenvalues = eigenvalues[:, 2]

    is_degenerate = largest_eigenvalues == 0
    largest_eigenvalues = np.where(is_degenerate, np.nan, largest_eigenvalues)

    features = np.empty((len(covariances), len(feature_names)), dtype=np.float64)
    for feature_index, feature_name in enumerate(feature_names):
        if feature_name == "linearity":
            features[:, feature_index] = (largest_eigenvalues - middle_eigenvalues) / largest_eigenvalues
        elif feature_name == "planarity":
            features[:, feature_index] = (middle_eigenvalues - smallest_eigenvalues) / largest_eigenvalues
        elif feature_name == "sphericity":
            features[:, feature_index] = smallest_eigenvalues / largest_eigenvalues
        else:
            features[:, feature_index] = np.where(is_degenerate, np.nan, 1 - np.abs(eigenvectors[:, 2, 0]))

    return features
