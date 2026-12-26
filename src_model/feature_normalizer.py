"""Train-only feature normalization for the neural warm-start project.

This module intentionally refuses to fit on validation, calibration, test, or
engineering-pilot data. Fitted statistics are serialized and reused unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

@dataclass
class TrainOnlyStandardizer:
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    feature_names: list[str] | None = None
    n_train_rows: int | None = None

    def fit(self, values: np.ndarray, split: str, feature_names: list[str] | None = None, scale_floor: float = 1e-8) -> "TrainOnlyStandardizer":
        if split != "train":
            raise PermissionError("Normalization statistics may only be fitted on split='train'")
        x=np.asarray(values,dtype=np.float64)
        if x.ndim!=2 or x.shape[0]<2 or not np.isfinite(x).all():
            raise ValueError("values must be finite 2-D array with at least two rows")
        if scale_floor<=0: raise ValueError("scale_floor must be positive")
        self.mean=x.mean(axis=0)
        std=x.std(axis=0,ddof=0)
        self.scale=np.maximum(std,scale_floor)
        self.feature_names=feature_names if feature_names is not None else [f"f{i}" for i in range(x.shape[1])]
        if len(self.feature_names)!=x.shape[1]: raise ValueError("feature_names length mismatch")
        self.n_train_rows=int(x.shape[0])
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None: raise RuntimeError("normalizer is not fitted")
        x=np.asarray(values,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=len(self.mean): raise ValueError("feature dimension mismatch")
        if not np.isfinite(x).all(): raise ValueError("values contain non-finite entries")
        return (x-self.mean)/self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None: raise RuntimeError("normalizer is not fitted")
        x=np.asarray(values,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=len(self.mean): raise ValueError("feature dimension mismatch")
        return x*self.scale+self.mean

    def save(self, path: str | Path) -> None:
        if self.mean is None or self.scale is None: raise RuntimeError("normalizer is not fitted")
        payload={"version":1,"fitted_split":"train","n_train_rows":self.n_train_rows,"feature_names":self.feature_names,"mean":self.mean.tolist(),"scale":self.scale.tolist(),"scale_definition":"max(population_std,feature-specific floor)"}
        Path(path).write_text(json.dumps(payload,indent=2),encoding="utf-8")

    @classmethod
    def load(cls,path: str|Path)->"TrainOnlyStandardizer":
        p=json.loads(Path(path).read_text(encoding="utf-8"))
        if p.get("fitted_split")!="train": raise ValueError("serialized normalizer was not fitted on train split")
        obj=cls(np.asarray(p["mean"],float),np.asarray(p["scale"],float),p["feature_names"],p["n_train_rows"])
        if not (np.isfinite(obj.mean).all() and np.isfinite(obj.scale).all() and (obj.scale>0).all()): raise ValueError("invalid serialized statistics")
        return obj
