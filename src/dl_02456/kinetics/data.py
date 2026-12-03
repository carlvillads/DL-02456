"""Data loading for FDG data for two-dissue compartment model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.interpolate as interpolate
import torch


@dataclass(frozen=True)
class SubjectRegionTensors:
    """ONe region one one subject. Time scaled by T tissue scaled by S and plasma scaled by S_P."""

    time_scale: float  # T [min]
    tissue_scale: float  # S [kBq/cc]
    plasma_scale: float  # S_P [kBq/cc]
    frame_time: torch.Tensor
    measured_activity: torch.Tensor  # c_m including all compartments
    plasma_time: torch.Tensor
    plasma_activity: torch.Tensor
    initial_plasma: float  # alpha / S_P
    collocation_time: torch.Tensor  # for network

    @property
    def plasma_tissue_ratio(self) -> float:  # noqa:D102
        return self.plasma_scale / self.tissue_scale


@dataclass(frozen=True)
class ArterialBlood:
    """Arterial samples, time in [min] and activity conc. in [kBq/ml]."""

    time: np.ndarray
    activity: np.ndarray  # decay counts

    def eval(self, time: np.ndarray) -> np.ndarray:
        """PCHIP iterpolation."""
        # should be the same as in the MATLAB:
        # <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html>
        values = interpolate.PchipInterpolator(self.time, self.activity, extrapolate=True)(
            time
        )  # interpolate to pet frame mid tiems
        return np.where(time < self.time[0], 0.0, values)


@dataclass(frozen=True)
class Examination:
    """One examination. Times in [min]."""

    subject_id: str  # NB subj 02 incorrect data exported from nru
    frame_start: np.ndarray
    frame_end: np.ndarray
    region_names: tuple[str, ...]
    region_activity: np.ndarray  # [kBq/cc]
    plasma: ArterialBlood
    # free: unbound in tissue
    whole_blood: ArterialBlood

    @property
    def frame_mid(self) -> np.ndarray:
        """Time activity curve mid-frame times."""
        return 0.5 * (self.frame_start + self.frame_end)

    def region_activity_curve(self, region_name: str) -> np.ndarray:
        """Activity curve for specific region."""
        return self.region_activity[:, self.region_names.index(region_name)]

    def valid_frame_mask(self, region_name: str) -> np.ndarray:
        """Locating first actual data index for valid frame mask."""
        activity = self.region_activity_curve(region_name)
        first_signal_idx = np.flatnonzero(activity > 0.0)[0]
        mask = activity != 0.0
        mask[:first_signal_idx] = True

        return mask


def read_blood_curve(path: Path) -> ArterialBlood:
    """Get blood data for time and actitvy."""
    table = pd.read_csv(path, sep="\t").dropna()  # avoid the NaN rows some of the files have
    return ArterialBlood(
        time=table.iloc[:, 0].to_numpy(float) / 60.0,  # seconds to minutes
        activity=table.iloc[:, 1].to_numpy(float),  # is already in [kBq/ml]?
    )


def load_subject(dataset_dir: Path, subject_id: str) -> Examination:
    """Get subject data and read table for all inputs."""
    subj_dir = dataset_dir.joinpath(subject_id)
    table = pd.read_csv(subj_dir.joinpath(f"{subject_id}-nonPVE.tac"), sep="\t")
    return Examination(
        subject_id=subject_id,
        frame_start=table.iloc[:, 0].to_numpy(float) / 60.0,  # s->min
        frame_end=table.iloc[:, 1].to_numpy(float) / 60.0,  # s->min
        region_names=tuple(table.columns[2:]),
        region_activity=table.iloc[:, 2:].to_numpy(float) / 1000.0,  # Bq->kBq
        plasma=read_blood_curve(subj_dir.joinpath(f"{subject_id}_Plasma.smpl")),
        whole_blood=read_blood_curve(subj_dir.joinpath(f"{subject_id}_WholeBlood.smpl")),
    )


def list_subject_ids(dataset_dir: Path) -> list[str]:
    """List for subject ids sorted."""
    return sorted(p.name for p in dataset_dir.iterdir() if p.is_dir())


def build_subject_region_tensors(
    exam: Examination,
    region_name: str,
    time_scale: float,
    collocation_point_count: int,
    smallest_collocation_time: float,
) -> SubjectRegionTensors:
    """Make all points same scale and valid for network."""
    valid = exam.valid_frame_mask(region_name)
    measured = exam.region_activity_curve(region_name)[valid]
    tissue_scale = float(measured.max())
    plasma_scale = float(exam.plasma.activity.max())

    # magic logarithmic spagin. should make many points in the first few minuts, and few in the end.
    # (geometmic spaging)
    collocation = np.concatenate(
        [[0.0], np.geomspace(smallest_collocation_time, time_scale, collocation_point_count - 1)]
    )

    _dtype = torch.get_default_dtype()
    return SubjectRegionTensors(
        time_scale=time_scale,
        tissue_scale=tissue_scale,
        plasma_scale=plasma_scale,
        frame_time=torch.as_tensor(
            np.asarray(exam.frame_mid[valid] / time_scale), dtype=_dtype
        ).reshape(-1, 1),
        measured_activity=torch.as_tensor(
            np.asarray(measured / tissue_scale), dtype=_dtype
        ).reshape(-1, 1),
        plasma_time=torch.as_tensor(
            np.asarray(exam.plasma.time / time_scale), dtype=_dtype
        ).reshape(-1, 1),
        plasma_activity=torch.as_tensor(
            np.asarray(exam.plasma.activity / plasma_scale), dtype=_dtype
        ).reshape(-1, 1),
        initial_plasma=float(exam.plasma.activity[0] / plasma_scale),
        collocation_time=torch.as_tensor(
            np.asarray(collocation / time_scale), dtype=_dtype
        ).reshape(-1, 1),
    )


@dataclass(frozen=True)
class KineticTensors:
    """Input class from measured data sampll files."""

    time_scale: float
    concentation_scale: float
    frame_time: torch.Tensor
    measured_activity: torch.Tensor
    whole_blood_at_frame: torch.Tensor
    collocation_time: torch.Tensor
    plasma_at_collocation: torch.Tensor
    # free_at_collocation: torch.Tensor


def build_training_tensors(
    exam: Examination,
    region_name: str,
    n_collocation_points: int,
    early_phase_end: float = 5.0,
    early_point_fraction: float = 0.5,
) -> KineticTensors:
    """Tensors for kinetic modeeling."""
    valid = exam.valid_frame_mask(region_name)
    frame_mid = exam.frame_mid[valid]  # in min
    measured = exam.region_activity_curve(region_name)[valid]
    time_scale = float(exam.frame_end[valid][-1])  # in min
    conc_scale = float(measured.max())

    # try to have an increased density of collocation points over the input-function peak
    early_point_count = int(early_point_fraction * n_collocation_points)
    collocation_min = np.concatenate(
        [
            np.linspace(0.0, early_phase_end, early_point_count, endpoint=False),
            np.linspace(early_phase_end, time_scale, n_collocation_points - early_point_count),
        ]
    )
    _dtype = torch.get_default_dtype()

    return KineticTensors(
        time_scale=time_scale,
        concentation_scale=conc_scale,
        frame_time=torch.as_tensor(frame_mid / time_scale, dtype=_dtype).reshape(-1, 1),
        measured_activity=torch.as_tensor(measured / conc_scale, dtype=_dtype).reshape(-1, 1),
        whole_blood_at_frame=torch.as_tensor(
            exam.whole_blood.eval(frame_mid) / conc_scale, dtype=_dtype
        ).reshape(-1, 1),
        collocation_time=torch.as_tensor(collocation_min / time_scale, dtype=_dtype).reshape(-1, 1),
        plasma_at_collocation=torch.as_tensor(
            exam.plasma.eval(collocation_min) / conc_scale, dtype=_dtype
        ).reshape(-1, 1),
        # free_at_collocation=torch.as_tensor(
        #    exam.free.eval(collocation_min) / conc_scale, dtype=_dtype
        # ).reshape(-1, 1)
    )
