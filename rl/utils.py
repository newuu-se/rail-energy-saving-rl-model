from bisect import bisect_right
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Mapping, Sequence


def read_links_file(path: str) -> list[dict[str, float | int]]:
    """Read the links file and return link data."""
    lines = []
    with open(path) as f:
        lines = [
            i.strip().split() for i in f.readlines()[2:] if i.strip()
        ]  # Skip the first two header lines

    return [
        {
            "link_id": int(line[0]),
            "from_node": int(line[1]),
            "to_node": int(line[2]),
            "length_m": float(line[3]),
            "speed_limit_mps": float(line[4]),
            "grade": float(line[6]),
            "curvature": float(line[7]),
        }
        for line in lines
    ]


@dataclass(frozen=True)
class ObservationNormalizer:
    """Observation scales matching the training environment's 19-value vector."""

    route_length_m: float
    speed_scale_mps: float
    grade_scale_perc: float
    energy_scale_kwh: float = 1.5
    speed_limit_scale_mps: float = 22.22
    time_fraction_max: float = 2.0
    acceleration_scale_mps2: float = 2.0
    next_stop_scale_m: float = 10_000.0

    @classmethod
    def from_links(
        cls, links: Sequence[Mapping[str, float | int]]
    ) -> "ObservationNormalizer":
        """Build route-dependent scales from the same links used for training."""
        if not links:
            raise ValueError("Cannot derive observation scales from an empty link list")

        route_length_m = sum(float(link["length_m"]) for link in links)
        speed_scale_mps = max(float(link["speed_limit_mps"]) for link in links) / 0.95
        grade_scale_perc = max(abs(float(link["grade"])) for link in links)
        if route_length_m <= 0 or speed_scale_mps <= 0:
            raise ValueError("Route length and maximum speed limit must be positive")
        # A completely flat route still needs a nonzero divisor for grade inputs.
        if grade_scale_perc == 0:
            grade_scale_perc = 1.0
        return cls(
            route_length_m=route_length_m,
            speed_scale_mps=speed_scale_mps,
            grade_scale_perc=grade_scale_perc,
        )

    def to_dict(self) -> dict[str, float]:
        """Return JSON-serializable scales to save beside model checkpoints."""
        return asdict(self)

    def normalize_speed(self, speed_mps: float) -> float:
        return speed_mps / self.speed_scale_mps

    def normalize_position(self, position_m: float) -> float:
        return position_m / self.route_length_m

    def normalize_grade(self, grade_perc: float) -> float:
        return grade_perc / self.grade_scale_perc

    @staticmethod
    def normalize_curvature(curvature: float) -> float:
        return curvature

    def normalize_energy(self, energy_kwh: float) -> float:
        return energy_kwh / self.energy_scale_kwh

    def normalize_speed_limit(self, speed_limit_mps: float) -> float:
        return speed_limit_mps / self.speed_limit_scale_mps

    def normalize_time(self, elapsed_s: float, deadline_s: float) -> float:
        if deadline_s <= 0:
            raise ValueError("Trip deadline must be positive")
        return min(elapsed_s / deadline_s, self.time_fraction_max)

    def normalize_behind(self, behind_distance_m: float) -> float:
        return max(0.0, behind_distance_m) / self.route_length_m

    def normalize_acceleration(self, acceleration_mps2: float) -> float:
        return acceleration_mps2 / self.acceleration_scale_mps2

    @staticmethod
    def normalize_notch(notch: float, max_notch: float) -> float:
        return notch / max(1.0, max_notch)

    def normalize_next_stop(self, distance_m: float) -> float:
        return min(distance_m, self.next_stop_scale_m) / self.next_stop_scale_m

    @staticmethod
    def normalize_target(target_fraction: float) -> float:
        return target_fraction

    @staticmethod
    def normalize_coast_flag(is_coasting: bool) -> float:
        return float(is_coasting)


def _value_at_progress(
    coordinates: Sequence[float], values: Sequence[float], progress: float
) -> float:
    """Linearly interpolate paired samples, clamping progress to their endpoints."""
    if len(coordinates) != len(values) or not coordinates:
        raise ValueError("Coordinates and values must have the same nonzero length")
    if not isfinite(progress):
        raise ValueError(f"Progress must be finite, got {progress}")
    if any(not isfinite(value) for value in coordinates):
        raise ValueError("Profile coordinates must all be finite")
    if any(
        coordinates[index] >= coordinates[index + 1]
        for index in range(len(coordinates) - 1)
    ):
        raise ValueError("Profile coordinates must be strictly increasing")
    if any(not isfinite(value) for value in values):
        raise ValueError("Profile values must all be finite")
    if progress <= coordinates[0]:
        return float(values[0])
    if progress >= coordinates[-1]:
        return float(values[-1])

    right = bisect_right(coordinates, progress)
    left = right - 1
    fraction = (progress - coordinates[left]) / (
        coordinates[right] - coordinates[left]
    )
    return float(values[left] + fraction * (values[right] - values[left]))


def value_at_distance(
    distances_m: Sequence[float], values: Sequence[float], distance_m: float
) -> float:
    """Interpolate a distance-indexed profile at the current route position."""
    return _value_at_progress(distances_m, values, distance_m)


def value_at_time(
    times_s: Sequence[float], values: Sequence[float], elapsed_s: float
) -> float:
    """Interpolate a time-indexed profile at the current elapsed time."""
    return _value_at_progress(times_s, values, elapsed_s)


def link_value_at_distance(
    links: Sequence[Mapping[str, float | int]], distance_m: float, field: str
) -> float:
    """Return a link's piecewise-constant field at a route distance."""
    if not links:
        raise ValueError("Cannot look up a distance in an empty link list")
    if not isfinite(distance_m):
        raise ValueError(f"Distance must be finite, got {distance_m}")
    if distance_m < 0:
        raise ValueError(f"Distance must be non-negative, got {distance_m}")

    end_m = 0.0
    for link in links:
        end_m += float(link["length_m"])
        if distance_m < end_m:
            return float(link[field])
    return float(links[-1][field])
