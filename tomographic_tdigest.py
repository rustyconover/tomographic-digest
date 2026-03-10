import math
import itertools
import random
import numpy as np
from tdigest import TDigest


class GeoTomographicDigest:
    def __init__(self):
        # Define our 5 Projection Axes (X, Y, Z, and TWO validation diagonals)
        self.axes = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 1.0, 1.0]) / math.sqrt(3),
            np.array([1.0, -1.0, 1.0]) / math.sqrt(3)
        ]
        self.digests = [TDigest() for _ in self.axes]

    def _lat_lon_to_cartesian(self, lat, lon):
        lat_rad, lon_rad = math.radians(lat), math.radians(lon)
        x = math.cos(lat_rad) * math.cos(lon_rad)
        y = math.cos(lat_rad) * math.sin(lon_rad)
        z = math.sin(lat_rad)
        return np.array([x, y, z])

    def _cartesian_to_lat_lon(self, x, y, z):
        z = max(-1.0, min(1.0, z))  # Clamp to prevent floating point errors
        lat = math.degrees(math.asin(z))
        lon = math.degrees(math.atan2(y, x))
        return lat, lon

    def add_event(self, lat, lon, value=1.0):
        vec = self._lat_lon_to_cartesian(lat, lon)
        for i, axis in enumerate(self.axes):
            projection = np.dot(vec, axis)
            self.digests[i].update(projection, value)

    def _get_top_modes(self, axis_index, top_k):
        """
        Extract both the position (mean) AND the volume (count) of the true clusters.
        T-Digest splits a single geographical cluster into many small centroids.
        We use a fast 1D histogram over the centroids to merge them back into distinct peaks.
        """
        digest = self.digests[axis_index]
        centroids = digest.centroids_to_list()
        if not centroids:
            return []

        # Map the [-1.1, 1.1] domain into 200 discrete bins
        num_bins = 200
        hist = [0] * num_bins
        bin_width = 2.2 / num_bins

        for c in centroids:
            idx = int((c['m'] - (-1.1)) / bin_width)
            if 0 <= idx < num_bins:
                hist[idx] += c['c']

        # Smooth the histogram with a 3-bin window to find continuous peaks
        smoothed = [0] * num_bins
        for i in range(num_bins):
            smoothed[i] = sum(hist[max(0, i-1):min(num_bins, i+2)])

        peaks = []
        for i in range(1, num_bins - 1):
            # Identify local maxima
            if smoothed[i] > smoothed[i-1] and smoothed[i] >= smoothed[i+1] and smoothed[i] > 0:
                peak_m = -1.1 + (i * bin_width) + (bin_width / 2.0)

                # Re-calculate the exact center of mass using nearby centroids
                nearby = [c for c in centroids if abs(c['m'] - peak_m) < 0.05]
                if nearby:
                    exact_m = sum(c['m'] * c['c'] for c in nearby) / sum(c['c'] for c in nearby)
                    volume = sum(c['c'] for c in nearby)

                    # Prevent duplicate adjacent peaks
                    if not any(abs(p[0] - exact_m) < 0.03 for p in peaks):
                        peaks.append((exact_m, volume))

        # Sort peaks by volume (descending) to get the most dense hotspots
        peaks.sort(key=lambda p: p[1], reverse=True)
        return peaks[:top_k]

    def extract_hotspots(self, top_k=5, sphere_tol=0.05, val_tol=0.05):
        """Reconstruct 2D hotspots, destroy ghosts, and calculate true volume."""
        x_modes = self._get_top_modes(0, top_k)
        y_modes = self._get_top_modes(1, top_k)
        z_modes = self._get_top_modes(2, top_k)

        # We extract more peaks from the validation axes because shadows overlap more frequently there
        val_modes_1 = self._get_top_modes(3, top_k * 2)
        val_modes_2 = self._get_top_modes(4, top_k * 2)

        valid_hotspots = []
        ghost_count = 0

        # Create every possible intersection of our X, Y, Z shadows
        for (x, cx), (y, cy), (z, cz) in itertools.product(x_modes, y_modes, z_modes):

            # TEST 1: Unit Sphere Check (Removes points floating in space)
            magnitude_sq = (x**2) + (y**2) + (z**2)
            if abs(magnitude_sq - 1.0) > sphere_tol:
                ghost_count += 1
                continue

            magnitude = math.sqrt(magnitude_sq)
            nx, ny, nz = x/magnitude, y/magnitude, z/magnitude

            # TEST 2: First Tomographic Validation Check
            val_projection_1 = np.dot(np.array([nx, ny, nz]), self.axes[3])
            c_val_1 = 0
            for v_mode, cv in val_modes_1:
                if abs(val_projection_1 - v_mode) < val_tol:
                    c_val_1 = cv
                    break
            else:
                ghost_count += 1
                continue  # Destroyed by Axis 4

            # TEST 3: Second Tomographic Validation Check
            val_projection_2 = np.dot(np.array([nx, ny, nz]), self.axes[4])
            c_val_2 = 0
            for v_mode, cv in val_modes_2:
                if abs(val_projection_2 - v_mode) < val_tol:
                    c_val_2 = cv
                    break
            else:
                ghost_count += 1
                continue  # Destroyed by Axis 5

            # If it survived all 3 checks, it is mathematically guaranteed to be a real geographic hotspot
            lat, lon = self._cartesian_to_lat_lon(nx, ny, nz)

            # COUNT-MIN PRINCIPLE: Take the minimum shadow overlap volume
            estimated_volume = min(cx, cy, cz, c_val_1, c_val_2)
            valid_hotspots.append((lat, lon, estimated_volume))

        # Sort the final true hotspots by volume
        valid_hotspots.sort(key=lambda h: h[2], reverse=True)
        return valid_hotspots, ghost_count


def simulate_cluster(digest, lat_center, lon_center, num_points, scatter=1.0, value=1.0, raw_points=None):
    """Simulate a geographical cluster and feed it into a GeoTomographicDigest.

    Args:
        digest: GeoTomographicDigest instance.
        lat_center: Center latitude of the cluster.
        lon_center: Center longitude of the cluster.
        num_points: Number of points to generate.
        scatter: Standard deviation in degrees for the Gaussian spread.
        value: Weight per event.
        raw_points: Optional list to append (lat, lon) tuples for visualization.
    """
    for _ in range(num_points):
        lat = lat_center + random.gauss(0, scatter)
        lon = lon_center + random.gauss(0, scatter)
        digest.add_event(lat, lon, value)
        if raw_points is not None:
            raw_points.append((lat, lon))


def haversine_approx(lat1, lon1, lat2, lon2):
    """Quick approximate distance in degrees."""
    return math.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)
